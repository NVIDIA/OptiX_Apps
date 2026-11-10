/*
 * Copyright (c) 2026 NVIDIA CORPORATION. All rights reserved.
 * Copyright (c) 2021-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#pragma once

#include <optix.h>
#include <optix_function_table.h>

#if OPTIX_VERSION >= 90100
#include <condition_variable>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace optix
{
namespace CompileWithTasks
{

inline void check( OptixResult res, const char* call, const char* file, unsigned int line )
{
    if( res != OPTIX_SUCCESS )
    {
        std::stringstream s;
        s << "Optix call in " << file << ", line " << line << " (" << call << ") failed with code " << res;
        throw std::runtime_error( s.str() );
    }
}
#define COMPILE_WITH_TASKS_CHECK( call ) check( call, #call, __FILE__, __LINE__ )


// Using the specified number of threads, execute the functions added to the work
// queue. Work can be added asynchronously by any other thread. Call terminate() to exit
// all the threads. The thread pool can be started up again after being
// terminated. Threads are started, but suspended until there is work in the queue.
struct ThreadPool
{
    std::vector<std::thread> m_pool;
    std::mutex               m_queueMutex;
    using FunctionType = std::function<void()>;
    std::deque<FunctionType> m_workQueue;
    bool                     m_killPool = false;
    std::condition_variable  m_condition;
    size_t                   m_activeWorkers = 0;
    std::condition_variable  m_idleCondition;

    void startPool( int numThreads )
    {
        m_killPool = false;  // Reset kill flag for restarting pool
        for( int i = 0; i < numThreads; ++i )
        {
          m_pool.emplace_back(std::bind(&ThreadPool::workerExecute, this));
        }
    }

    ~ThreadPool()
    {
        if( !m_pool.empty() )
        {
            terminate();
        }
    }

    void addWork( FunctionType&& function )
    {
        {
            std::lock_guard<std::mutex> lock( m_queueMutex );
            m_workQueue.push_back( function );
        }
        // Wake up one thread to handle this new job if it's not already awake.
        m_condition.notify_one();
    }

    // A completed OptiX module can still have application callbacks returning
    // from executeTask. Keep batch state and input buffers alive until the work
    // queue and all callbacks, including those which enqueue children, drain.
    void waitIdle()
    {
        std::unique_lock<std::mutex> lock( m_queueMutex );
        m_idleCondition.wait( lock, [this]
        {
            return m_workQueue.empty() && m_activeWorkers == 0;
        } );
    }

    void workerExecute()
    {
        while( true )
        {
            FunctionType work;
            {
                std::unique_lock<std::mutex> lock( m_queueMutex );

                // Sit here and wait until there's some work to do or we are terminating the pool
                m_condition.wait( lock, [this]
                {
                    return !m_workQueue.empty() || m_killPool;
                } );
                if( m_killPool )
                {
                  break;
                }
                work = std::move( m_workQueue.front() );
                m_workQueue.pop_front();
                ++m_activeWorkers;
            }
            work();
            {
                std::lock_guard<std::mutex> lock( m_queueMutex );
                --m_activeWorkers;
                if( m_workQueue.empty() && m_activeWorkers == 0 )
                {
                    m_idleCondition.notify_all();
                }
            }
        }
    }

    void terminate()
    {
        {
            std::unique_lock<std::mutex> lock( m_queueMutex );
            m_killPool = true;
            // Drop unstarted work on failure; join all running tasks before releasing modules.
            m_workQueue.clear();
        }
        // Wake all threads, so they can exit the work/wait loop.
        m_condition.notify_all();
        for( size_t i = 0; i < m_pool.size(); ++i )
        {
          m_pool[i].join();
        }
        m_pool.clear();
    }
};

// Compiles one or more OptixModules using multiple threads contained in m_threadPool. As new
// tasks are generated from calling optixTaskExecute, add more work to the thread pool.
class OptixTaskExecutePool
{
  public:
    explicit OptixTaskExecutePool( const OptixFunctionTable& api )
    : m_api( api )
    {
    }

    ~OptixTaskExecutePool()
    {
        // Join workers before the state mutex and condition variable are destroyed.
        m_threadPool.terminate();
    }

    ThreadPool   m_threadPool;
    // Maximum child tasks returned by one optixTaskExecute call. These are
    // queued on m_threadPool; this does not set the worker-thread count.
    unsigned int m_maxNumAdditionalTasks;

    // Add a module compilation task to the work queue.
    void addTaskAndExecute( OptixTask task, OptixModule module, OptixModuleCompileState& state )
    {
        if( task )
        {
          m_threadPool.addWork([task, module, &state, this]()
                               { executeTask(task, module, state); });
        }
    }

    // Monitor the work queue and wait until the compile tasks for all of the
    // OptixModules and their callbacks have completed. On an exception, the
    // caller must terminate/destroy the pool before releasing batch storage.
    OptixResult waitForModuleTasks( OptixModuleCompileState* states, size_t numStates )
    {
        std::unique_lock<std::mutex> lock( m_mutex );
        OptixResult                  result = OPTIX_SUCCESS;
        for( unsigned int i = 0; i < numStates; ++i )
        {
            OptixModuleCompileState& state = states[i];
            m_cv.wait( lock, [&]
            {
                return m_failure || state == OPTIX_MODULE_COMPILE_STATE_FAILED || state == OPTIX_MODULE_COMPILE_STATE_COMPLETED;
            } );
            if( m_failure )
            {
              std::rethrow_exception(m_failure);
            }
            result = state == OPTIX_MODULE_COMPILE_STATE_FAILED || state == OPTIX_MODULE_COMPILE_STATE_IMPENDING_FAILURE ? OPTIX_ERROR_UNKNOWN : result;
        }
        // Workers acquire m_mutex while updating compilation states, so release
        // it before draining. The persistent pool stays available for reuse.
        lock.unlock();
        m_threadPool.waitIdle();
        lock.lock();
        if( m_failure )
        {
            std::rethrow_exception( m_failure );
        }
        return result;
    }

    // Wait until the task for the OptiXModule has completed.
    OptixResult waitForModuleTask( OptixModuleCompileState& state )
    {
        return waitForModuleTasks( &state, 1 );
    }

  private:
    const OptixFunctionTable& m_api;
    std::exception_ptr        m_failure;
    std::condition_variable   m_cv;
    std::mutex                m_mutex;

    void executeTask( OptixTask task, OptixModule module, OptixModuleCompileState& state ) try
    {
        // When we execute the task, OptiX can generate upto the number of additional
        // tasks that we provide. [0..m_maxNumAdditionalTasks] are valid values for
        // numAdditionalTasksCreated.
        std::vector<OptixTask> additionalTasks( m_maxNumAdditionalTasks );
        unsigned int           numAdditionalTasksCreated;
        COMPILE_WITH_TASKS_CHECK( m_api.optixTaskExecute( task, additionalTasks.data(), m_maxNumAdditionalTasks, &numAdditionalTasksCreated ) );
        for( unsigned int i = 0; i < numAdditionalTasksCreated; ++i )
        {
            // Capture additionalTasks[i] by value since it will go out of scope.
            OptixTask task = additionalTasks[i];
            if( task )
            {
              m_threadPool.addWork([task, module, &state, this]()
                                   { executeTask(task, module, state); });
            }
        }
        {
            std::lock_guard<std::mutex> lock( m_mutex );
            COMPILE_WITH_TASKS_CHECK( m_api.optixModuleGetCompilationState( module, &state ) );
        }
        // Notify the thread calling executeTaskAndWait that a task has finished
        // executing.
        m_cv.notify_all();
    }
    catch( ... )
    {
        {
            std::lock_guard<std::mutex> lock( m_mutex );
            if( !m_failure )
            {
              m_failure = std::current_exception();
            }
        }
        m_cv.notify_all();
    }
};

}  // end namespace CompileWithTasks
}  // end namespace optix

#undef COMPILE_WITH_TASKS_CHECK
#endif
