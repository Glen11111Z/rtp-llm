#if !defined(__HGGCRT_DRIVER_TYPES_H__)
#define __HGGCRT_DRIVER_TYPES_H__

#include "hggcrt_host_defines.h"

#if !defined(USE_HGGC_RUNTIME) && !defined(__HGGCCC__)
#include "hggcrt_vector_types.h"
#endif

/**
 * \defgroup HGGCRT_TYPES Data types used by HGGC Runtime
 * \ingroup HGGCRT
 *
 * @{
 */

/*******************************************************************************
*                                                                              *
*  TYPE DEFINITIONS USED BY RUNTIME API                                        *
*                                                                              *
*******************************************************************************/

#if !defined(__HGGCCC_RTC__)
#include <limits.h>
#include <stddef.h>
#endif /* !defined(__HGGCCC_RTC__) */

#define hggcHostAllocDefault                0x00    /**< Default page-locked allocation flag */
#define hggcHostAllocPortable               0x01    /**< Pinned memory accessible by all HGGC contexts */
#define hggcHostAllocMapped                 0x02    /**< Map allocation into device space */
#define hggcHostAllocWriteCombined          0x04    /**< Write-combined memory */
#define hggcHostAlloc64KPage                0x80000 /**< Use 64K page size */

#define hggcHostRegisterDefault             0x00  /**< Default host memory registration flag */
#define hggcHostRegisterPortable            0x01  /**< Pinned memory accessible by all HGGC contexts */
#define hggcHostRegisterMapped              0x02  /**< Map registered memory into device space */
#define hggcHostRegisterIoMemory            0x04  /**< Memory-mapped I/O space */
#define hggcHostRegisterReadOnly            0x08  /**< Memory-mapped read-only */

#define hggcPeerAccessDefault               0x00  /**< Default peer addressing enable flag */

#define hggcStreamDefault                   0x00  /**< Default stream flag */
#define hggcStreamNonBlocking               0x01  /**< Stream does not synchronize with stream 0 (the NULL stream) */

 /**
 * Legacy stream handle
 *
 * Stream handle that can be passed as a hggcStream_t to use an implicit stream
 * with legacy synchronization behavior.
 *
 * See details of the \link_sync_behavior
 */
#define hggcStreamLegacy                    ((hggcStream_t)0x1)

/**
 * Per-thread stream handle
 *
 * Stream handle that can be passed as a hggcStream_t to use an implicit stream
 * with per-thread synchronization behavior.
 *
 * See details of the \link_sync_behavior
 */
#define hggcStreamPerThread                 ((hggcStream_t)0x2)

#define hggcEventDefault                    0x00  /**< Default event flag */
#define hggcEventBlockingSync               0x01  /**< Event uses blocking synchronization */
#define hggcEventDisableTiming              0x02  /**< Event will not record timing data */
#define hggcEventInterprocess               0x04  /**< Event is suitable for interprocess use. hggcEventDisableTiming must be set */

#define hggcEventRecordDefault              0x00  /**< Default event record flag */
#define hggcEventRecordExternal             0x01  /**< Event is captured in the graph as an external event node when performing stream capture */

#define hggcEventWaitDefault                0x00  /**< Default event wait flag */
#define hggcEventWaitExternal               0x01  /**< Event is captured in the graph as an external event node when performing stream capture */

#define hggcDeviceScheduleAuto              0x00  /**< Device flag - Automatic scheduling */
#define hggcDeviceScheduleSpin              0x01  /**< Device flag - Spin default scheduling */
#define hggcDeviceScheduleYield             0x02  /**< Device flag - Yield default scheduling */
#define hggcDeviceScheduleBlockingSync      0x04  /**< Device flag - Use blocking synchronization */
#define hggcDeviceBlockingSync              0x04  /**< Device flag - Use blocking synchronization \
                                                    *  \deprecated This flag was deprecated as of HGGC 4.0 and \
                                                    *  replaced with ::hggcDeviceScheduleBlockingSync. */
#define hggcDeviceScheduleMask              0x07  /**< Device schedule flags mask */
#define hggcDeviceMapHost                   0x08  /**< Device flag - Support mapped pinned allocations */
#define hggcDeviceLmemResizeToMax           0x10  /**< Device flag - Keep local memory allocation after launch */
#define hggcDeviceSyncMemops                0x80  /**< Device flag - Ensure synchronous memory operations on this context will synchronize */
#define hggcDeviceMask                      0x1f  /**< Device flags mask */

#define hggcArrayDefault                    0x00  /**< Default HGGC array allocation flag */
#define hggcArrayLayered                    0x01  /**< Must be set in hggcMalloc3DArray to create a layered HGGC array */
#define hggcArraySurfaceLoadStore           0x02  /**< Must be set in hggcMallocArray or hggcMalloc3DArray in order to bind surfaces to the HGGC array */
#define hggcArrayCubemap                    0x04  /**< Must be set in hggcMalloc3DArray to create a cubemap HGGC array */
#define hggcArrayTextureGather              0x08  /**< Must be set in hggcMallocArray or hggcMalloc3DArray in order to perform texture gather operations on the HGGC array */
#define hggcArrayColorAttachment            0x20  /**< Must be set in hggcExternalMemoryGetMappedMipmappedArray if the mipmapped array is used as a color target in a graphics API */
#define hggcArraySparse                     0x40  /**< Must be set in hggcMallocArray, hggcMalloc3DArray or hggcMallocMipmappedArray in order to create a sparse HGGC array or HGGC mipmapped array */
#define hggcArrayDeferredMapping            0x80  /**< Must be set in hggcMallocArray, hggcMalloc3DArray or hggcMallocMipmappedArray in order to create a deferred mapping HGGC array or HGGC mipmapped array */

#define hggcIpcMemLazyEnablePeerAccess      0x01  /**< Automatically enable peer access between remote devices as needed */

#define hggcMemAttachGlobal                 0x01  /**< Memory can be accessed by any stream on any device*/
#define hggcMemAttachHost                   0x02  /**< Memory cannot be accessed by any stream on any device */
#define hggcMemAttachSingle                 0x04  /**< Memory can only be accessed by a single stream on the associated device */

#define hggcOccupancyDefault                0x00  /**< Default behavior */
#define hggcOccupancyDisableCachingOverride 0x01  /**< Assume global caching is enabled and cannot be automatically turned off */

#define hggcCpuDeviceId                     ((int)-1) /**< Device id that represents the CPU */
#define hggcInvalidDeviceId                 ((int)-2) /**< Device id that represents an invalid device */
#define hggcInitDeviceFlagsAreValid         0x01  /**< Tell the HGGC runtime that DeviceFlags is being set in hggcInitDevice call */

/**
 * If set, each kernel launched as part of ::hggcLaunchCooperativeKernelMultiDevice only
 * waits for prior work in the stream corresponding to that GPU to complete before the
 * kernel begins execution.
 */
#define hggcCooperativeLaunchMultiDeviceNoPreSync  0x01

/**
 * If set, any subsequent work pushed in a stream that participated in a call to
 * ::hggcLaunchCooperativeKernelMultiDevice will only wait for the kernel launched on
 * the GPU corresponding to that stream to complete before it begins execution.
 */
#define hggcCooperativeLaunchMultiDeviceNoPostSync 0x02

/** \cond impl_private */
#if defined(__DOXYGEN_ONLY__) || defined(HGGC_ENABLE_DEPRECATED)
#define __HGGC_DEPRECATED
#elif defined(_MSC_VER)
#define __HGGC_DEPRECATED __declspec(deprecated)
#elif defined(__GNUC__)
#define __HGGC_DEPRECATED __attribute__((deprecated))
#else
#define __HGGC_DEPRECATED
#endif
/** \endcond impl_private */

/*******************************************************************************
*                                                                              *
*                                                                              *
*                                                                              *
*******************************************************************************/

/**
 * HGGC error types
 */
#ifdef __cplusplus
enum __device_builtin__ hggcError : int
#else
enum __device_builtin__ hggcError
#endif
{
    /**
     * The API call returned with no errors. In the case of query calls, this
     * also means that the operation being queried is complete (see
     * ::hggcEventQuery() and ::hggcStreamQuery()).
     */
    hggcSuccess                           =      0,

    /**
     * This indicates that one or more of the parameters passed to the API call
     * is not within an acceptable range of values.
     */
    hggcErrorInvalidValue                 =     1,

    /**
     * The API call failed because it was unable to allocate enough memory to
     * perform the requested operation.
     */
    hggcErrorMemoryAllocation             =      2,

    /**
     * The API call failed because the HGGC driver and runtime could not be
     * initialized.
     */
    hggcErrorInitializationError          =      3,

    /**
     * This indicates that a HGGC Runtime API call cannot be executed because
     * it is being called during process shut down, at a point in time after
     * HGGC driver has been unloaded.
     */
    hggcErrorHggcrtUnloading              =     4,

    /**
     * This indicates profiler is not initialized for this run. This can
     * happen when the application is running with external profiling tools
     * like visual profiler.
     */
    hggcErrorProfilerDisabled             =     5,

    /**
     * This indicates that a kernel launch is requesting resources that can
     * never be satisfied by the current device. Requesting more shared memory
     * per block than the device supports will trigger this error, as will
     * requesting too many threads or blocks. See ::hggcDeviceProp for more
     * device limitations.
     */
    hggcErrorInvalidConfiguration         =      9,

    /**
     * This indicates that one or more of the pitch-related parameters passed
     * to the API call is not within the acceptable range for pitch.
     */
    hggcErrorInvalidPitchValue            =     12,

    /**
     * This indicates that the symbol name/identifier passed to the API call
     * is not a valid name or identifier.
     */
    hggcErrorInvalidSymbol                =     13,

    /**
     * This indicates that the direction of the memcpy passed to the API call is
     * not one of the types specified by ::hggcMemcpyKind.
     */
    hggcErrorInvalidMemcpyDirection       =     21,

    /**
     * This indicates that the installed HGGC driver is older than the
     * HGGC runtime library. This is not a supported configuration. Users should
     * install an updated driver to allow the application to run.
     */
    hggcErrorInsufficientDriver           =     35,

    /**
     * This indicates that the API call requires a newer HGGC driver than the one
     * currently installed. Users should install an updated NVIDIA HGGC driver
     * to allow the API call to succeed.
     */
    hggcErrorCallRequiresNewerDriver      =     36,

    /**
     * This indicates that the surface passed to the API call is not a valid
     * surface.
     */
    hggcErrorInvalidSurface               =     37,

    /**
     * This indicates that multiple global or constant variables (across separate
     * HGGC source files in the application) share the same string name.
     */
    hggcErrorDuplicateVariableName        =     43,

    /**
     * This indicates that multiple textures (across separate HGGC source
     * files in the application) share the same string name.
     */
    hggcErrorDuplicateTextureName         =     44,

    /**
     * This indicates that multiple surfaces (across separate HGGC source
     * files in the application) share the same string name.
     */
    hggcErrorDuplicateSurfaceName         =     45,

    /**
     * This indicates that all HGGC devices are busy or unavailable at the current
     * time. Devices are often busy/unavailable due to use of
     * ::hggcComputeModeProhibited, ::hggcComputeModeExclusiveProcess, or when long
     * running HGGC kernels have filled up the GPU and are blocking new work
     * from starting. They can also be unavailable due to memory constraints
     * on a device that already has active HGGC work being performed.
     */
    hggcErrorDevicesUnavailable           =     46,

    /**
     * This indicates that the current context is not compatible with this
     * the HGGC Runtime. This can only occur if you are using HGGC
     * Runtime/Driver interoperability and have created an existing Driver
     * context using the driver API. The Driver context may be incompatible
     * either because the Driver context was created using an older version
     * of the API, because the Runtime API call expects a primary driver
     * context and the Driver context is not primary, or because the Driver
     * context has been destroyed. Please see \ref HGGCRT_DRIVER "Interactions
     * with the HGGC Driver API" for more information.
     */
    hggcErrorIncompatibleDriverContext    =     49,

    /**
     * The device function being invoked (usually via ::hggcLaunchKernel()) was not
     * previously configured via the ::hggcConfigureCall() function.
     */
    hggcErrorMissingConfiguration         =      52,

    /**
     * This error indicates that a device runtime grid launch did not occur
     * because the depth of the child grid would exceed the maximum supported
     * number of nested grid launches.
     */
    hggcErrorLaunchMaxDepthExceeded       =     65,

    /**
     * This error indicates that a grid launch did not occur because the kernel
     * uses file-scoped textures which are unsupported by the device runtime.
     * Kernels launched via the device runtime only support textures created with
     * the Texture Object API's.
     */
    hggcErrorLaunchFileScopedTex          =     66,

    /**
     * This error indicates that a grid launch did not occur because the kernel
     * uses file-scoped surfaces which are unsupported by the device runtime.
     * Kernels launched via the device runtime only support surfaces created with
     * the Surface Object API's.
     */
    hggcErrorLaunchFileScopedSurf         =     67,

    /**
     * This error indicates that a call to ::hggcDeviceSynchronize made from
     * the device runtime failed because the call was made at grid depth greater
     * than than either the default (2 levels of grids) or user specified device
     * limit ::hggcLimitDevRuntimeSyncDepth. To be able to synchronize on
     * launched grids at a greater depth successfully, the maximum nested
     * depth at which ::hggcDeviceSynchronize will be called must be specified
     * with the ::hggcLimitDevRuntimeSyncDepth limit to the ::hggcDeviceSetLimit
     * api before the host-side launch of a kernel using the device runtime.
     * Keep in mind that additional levels of sync depth require the runtime
     * to reserve large amounts of device memory that cannot be used for
     * user allocations. Note that ::hggcDeviceSynchronize made from device
     * runtime is only supported on devices of compute capability < 9.0.
     */
    hggcErrorSyncDepthExceeded            =     68,

    /**
     * This error indicates that a device runtime grid launch failed because
     * the launch would exceed the limit ::hggcLimitDevRuntimePendingLaunchCount.
     * For this launch to proceed successfully, ::hggcDeviceSetLimit must be
     * called to set the ::hggcLimitDevRuntimePendingLaunchCount to be higher
     * than the upper bound of outstanding launches that can be issued to the
     * device runtime. Keep in mind that raising the limit of pending device
     * runtime launches will require the runtime to reserve device memory that
     * cannot be used for user allocations.
     */
    hggcErrorLaunchPendingCountExceeded   =     69,

    /**
     * The requested device function does not exist or is not compiled for the
     * proper device architecture.
     */
    hggcErrorInvalidDeviceFunction        =      98,

    /**
     * This indicates that no HGGC-capable devices were detected by the installed
     * HGGC driver.
     */
    hggcErrorNoDevice                     =     100,

    /**
     * This indicates that the device ordinal supplied by the user does not
     * correspond to a valid HGGC device or that the action requested is
     * invalid for the specified device.
     */
    hggcErrorInvalidDevice                =     101,

    /**
     * This indicates that the device doesn't have a valid Grid License.
     */
    hggcErrorDeviceNotLicensed            =     102,

   /**
    * By default, the HGGC runtime may perform a minimal set of self-tests,
    * as well as HGGC driver tests, to establish the validity of both.
    * Introduced in HGGC 11.2, this error return indicates that at least one
    * of these tests has failed and the validity of either the runtime
    * or the driver could not be established.
    */
   hggcErrorSoftwareValidityNotEstablished  =     103,

    /**
     * This indicates an internal startup failure in the HGGC runtime.
     */
    hggcErrorStartupFailure               =    127,

    /**
     * This indicates that the device kernel image is invalid.
     */
    hggcErrorInvalidKernelImage           =     200,

    /**
     * This most frequently indicates that there is no context bound to the
     * current thread. This can also be returned if the context passed to an
     * API call is not a valid handle (such as a context that has had
     * ::cuCtxDestroy() invoked on it). This can also be returned if a user
     * mixes different API versions (i.e. 3010 context with 3020 API calls).
     * See ::cuCtxGetApiVersion() for more details.
     */
    hggcErrorDeviceUninitialized          =     201,

    /**
     * This indicates that the buffer object could not be mapped.
     */
    hggcErrorMapBufferObjectFailed        =     205,

    /**
     * This indicates that the buffer object could not be unmapped.
     */
    hggcErrorUnmapBufferObjectFailed      =     206,

    /**
     * This indicates that the specified array is currently mapped and thus
     * cannot be destroyed.
     */
    hggcErrorArrayIsMapped                =     207,

    /**
     * This indicates that the resource is already mapped.
     */
    hggcErrorAlreadyMapped                =     208,

    /**
     * This indicates that there is no kernel image available that is suitable
     * for the device. This can occur when a user specifies code generation
     * options for a particular HGGC source file that do not include the
     * corresponding device configuration.
     */
    hggcErrorNoKernelImageForDevice       =     209,

    /**
     * This indicates that a resource has already been acquired.
     */
    hggcErrorAlreadyAcquired              =     210,

    /**
     * This indicates that a resource is not mapped.
     */
    hggcErrorNotMapped                    =     211,

    /**
     * This indicates that a mapped resource is not available for access as an
     * array.
     */
    hggcErrorNotMappedAsArray             =     212,

    /**
     * This indicates that a mapped resource is not available for access as a
     * pointer.
     */
    hggcErrorNotMappedAsPointer           =     213,

    /**
     * This indicates that an uncorrectable ECC error was detected during
     * execution.
     */
    hggcErrorECCUncorrectable             =     214,

    /**
     * This indicates that the ::hggcLimit passed to the API call is not
     * supported by the active device.
     */
    hggcErrorUnsupportedLimit             =     215,

    /**
     * This indicates that a call tried to access an exclusive-thread device that
     * is already in use by a different thread.
     */
    hggcErrorDeviceAlreadyInUse           =     216,

    /**
     * This error indicates that P2P access is not supported across the given
     * devices.
     */
    hggcErrorPeerAccessUnsupported        =     217,

    /**
     * An ASM compilation failed. The runtime may fall back to compiling ASM if
     * an application does not contain a suitable binary for the current device.
     */
    hggcErrorInvalidAsm                   =     218,

    /**
     * This indicates that an uncorrectable ICNLINK error was detected during the
     * execution.
     */
    hggcErrorIcnlinkUncorrectable         =     220,

    /**
     * This indicates that the ASM JIT compiler library was not found. The JIT Compiler
     * library is used for ASM compilation. The runtime may fall back to compiling ASM
     * if an application does not contain a suitable binary for the current device.
     */
    hggcErrorJitCompilerNotFound          =     221,

    /**
     * This indicates that the provided ASM was compiled with an unsupported toolchain.
     * The most common reason for this, is the ASM was generated by a compiler newer
     * than what is supported by the HGGC driver and ASM JIT compiler.
     */
    hggcErrorUnsupportedAsmVersion        =     222,

    /**
     * This indicates that the JIT compilation was disabled. The JIT compilation compiles
     * ASM. The runtime may fall back to compiling ASM if an application does not contain
     * a suitable binary for the current device.
     */
    hggcErrorJitCompilationDisabled       =     223,

    /**
     * This indicates that the provided execution affinity is not supported by the device.
     */
    hggcErrorUnsupportedExecAffinity      =     224,

    /**
     * This indicates that the code to be compiled by the ASM JIT contains
     * unsupported call to hggcDeviceSynchronize.
     */
    hggcErrorUnsupportedDevSideSync       =     225,

    /**
     * This indicates that the device kernel source is invalid.
     */
    hggcErrorInvalidSource                =     300,

    /**
     * This indicates that the file specified was not found.
     */
    hggcErrorFileNotFound                 =     301,

    /**
     * This indicates that a link to a shared object failed to resolve.
     */
    hggcErrorSharedObjectSymbolNotFound   =     302,

    /**
     * This indicates that initialization of a shared object failed.
     */
    hggcErrorSharedObjectInitFailed       =     303,

    /**
     * This error indicates that an OS call failed.
     */
    hggcErrorOperatingSystem              =     304,

    /**
     * This indicates that a resource handle passed to the API call was not
     * valid. Resource handles are opaque types like ::hggcStream_t and
     * ::hggcEvent_t.
     */
    hggcErrorInvalidResourceHandle        =     400,

    /**
     * This indicates that a resource required by the API call is not in a
     * valid state to perform the requested operation.
     */
    hggcErrorIllegalState                 =     401,

    /**
     * This indicates an attempt was made to introspect an object in a way that
     * would discard semantically important information. This is either due to
     * the object using funtionality newer than the API version used to
     * introspect it or omission of optional return arguments.
     */
    hggcErrorLossyQuery                   =     402,

    /**
     * This indicates that a named symbol was not found. Examples of symbols
     * are global/constant variable names, driver function names, texture names,
     * and surface names.
     */
    hggcErrorSymbolNotFound               =     500,

    /**
     * This indicates that asynchronous operations issued previously have not
     * completed yet. This result is not actually an error, but must be indicated
     * differently than ::hggcSuccess (which indicates completion). Calls that
     * may return this value include ::hggcEventQuery() and ::hggcStreamQuery().
     */
    hggcErrorNotReady                     =     600,

    /**
     * The device encountered a load or store instruction on an invalid memory address.
     * This leaves the process in an inconsistent state and any further HGGC work
     * will return the same error. To continue using HGGC, the process must be terminated
     * and relaunched.
     */
    hggcErrorIllegalAddress               =     700,

    /**
     * This indicates that a launch did not occur because it did not have
     * appropriate resources. Although this error is similar to
     * ::hggcErrorInvalidConfiguration, this error usually indicates that the
     * user has attempted to pass too many arguments to the device kernel, or the
     * kernel launch specifies too many threads for the kernel's register count.
     */
    hggcErrorLaunchOutOfResources         =      701,

    /**
     * This indicates that the device kernel took too long to execute. This can
     * only occur if timeouts are enabled - see the device property
     * \ref ::hggcDeviceProp::kernelExecTimeoutEnabled "kernelExecTimeoutEnabled"
     * for more information.
     * This leaves the process in an inconsistent state and any further HGGC work
     * will return the same error. To continue using HGGC, the process must be terminated
     * and relaunched.
     */
    hggcErrorLaunchTimeout                =      702,

    /**
     * This error indicates a kernel launch that uses an incompatible texturing
     * mode.
     */
    hggcErrorLaunchIncompatibleTexturing  =     703,

    /**
     * This error indicates that a call to ::hggcDeviceEnablePeerAccess() is
     * trying to re-enable peer addressing on from a context which has already
     * had peer addressing enabled.
     */
    hggcErrorPeerAccessAlreadyEnabled     =     704,

    /**
     * This error indicates that ::hggcDeviceDisablePeerAccess() is trying to
     * disable peer addressing which has not been enabled yet via
     * ::hggcDeviceEnablePeerAccess().
     */
    hggcErrorPeerAccessNotEnabled         =     705,

    /**
     * This indicates that the user has called ::hggcSetValidDevices(),
     * ::hggcSetDeviceFlags(), ::hggcD3D9SetDirect3DDevice(),
     * ::hggcD3D10SetDirect3DDevice, ::hggcD3D11SetDirect3DDevice(), or
     * ::hggcVDPAUSetVDPAUDevice() after initializing the HGGC runtime by
     * calling non-device management operations (allocating memory and
     * launching kernels are examples of non-device management operations).
     * This error can also be returned if using runtime/driver
     * interoperability and there is an existing ::HGcontext active on the
     * host thread.
     */
    hggcErrorSetOnActiveProcess           =     708,

    /**
     * This error indicates that the context current to the calling thread
     * has been destroyed using ::cuCtxDestroy, or is a primary context which
     * has not yet been initialized.
     */
    hggcErrorContextIsDestroyed           =     709,

    /**
     * An assert triggered in device code during kernel execution. The device
     * cannot be used again. All existing allocations are invalid. To continue
     * using HGGC, the process must be terminated and relaunched.
     */
    hggcErrorAssert                        =    710,

    /**
     * This error indicates that the hardware resources required to enable
     * peer access have been exhausted for one or more of the devices
     * passed to ::hggcEnablePeerAccess().
     */
    hggcErrorTooManyPeers                 =     711,

    /**
     * This error indicates that the memory range passed to ::hggcHostRegister()
     * has already been registered.
     */
    hggcErrorHostMemoryAlreadyRegistered  =     712,

    /**
     * This error indicates that the pointer passed to ::hggcHostUnregister()
     * does not correspond to any currently registered memory region.
     */
    hggcErrorHostMemoryNotRegistered      =     713,

    /**
     * Device encountered an error in the call stack during kernel execution,
     * possibly due to stack corruption or exceeding the stack size limit.
     * This leaves the process in an inconsistent state and any further HGGC work
     * will return the same error. To continue using HGGC, the process must be terminated
     * and relaunched.
     */
    hggcErrorHardwareStackError           =     714,

    /**
     * The device encountered an illegal instruction during kernel execution
     * This leaves the process in an inconsistent state and any further HGGC work
     * will return the same error. To continue using HGGC, the process must be terminated
     * and relaunched.
     */
    hggcErrorIllegalInstruction           =     715,

    /**
     * The device encountered a load or store instruction
     * on a memory address which is not aligned.
     * This leaves the process in an inconsistent state and any further HGGC work
     * will return the same error. To continue using HGGC, the process must be terminated
     * and relaunched.
     */
    hggcErrorMisalignedAddress            =     716,

    /**
     * While executing a kernel, the device encountered an instruction
     * which can only operate on memory locations in certain address spaces
     * (global, shared, or local), but was supplied a memory address not
     * belonging to an allowed address space.
     * This leaves the process in an inconsistent state and any further HGGC work
     * will return the same error. To continue using HGGC, the process must be terminated
     * and relaunched.
     */
    hggcErrorInvalidAddressSpace          =     717,

    /**
     * The device encountered an invalid program counter.
     * This leaves the process in an inconsistent state and any further HGGC work
     * will return the same error. To continue using HGGC, the process must be terminated
     * and relaunched.
     */
    hggcErrorInvalidPc                    =     718,

    /**
     * An exception occurred on the device while executing a kernel. Common
     * causes include dereferencing an invalid device pointer and accessing
     * out of bounds shared memory. Less common cases can be system specific - more
     * information about these cases can be found in the system specific user guide.
     * This leaves the process in an inconsistent state and any further HGGC work
     * will return the same error. To continue using HGGC, the process must be terminated
     * and relaunched.
     */
    hggcErrorLaunchFailure                =      719,

    /**
     * This error indicates that the number of blocks launched per grid for a kernel that was
     * launched via either ::hggcLaunchCooperativeKernel or ::hggcLaunchCooperativeKernelMultiDevice
     * exceeds the maximum number of blocks as allowed by ::hggcOccupancyMaxActiveBlocksPerMultiprocessor
     * or ::hggcOccupancyMaxActiveBlocksPerMultiprocessorWithFlags times the number of multiprocessors
     * as specified by the device attribute ::hggcDevAttrMultiProcessorCount.
     */
    hggcErrorCooperativeLaunchTooLarge    =     720,

    /**
     * This error indicates the attempted operation is not permitted.
     */
    hggcErrorNotPermitted                 =     800,

    /**
     * This error indicates the attempted operation is not supported
     * on the current system or device.
     */
    hggcErrorNotSupported                 =     801,

    /**
     * This error indicates that the system is not yet ready to start any HGGC
     * work.  To continue using HGGC, verify the system configuration is in a
     * valid state and all required driver daemons are actively running.
     * More information about this error can be found in the system specific
     * user guide.
     */
    hggcErrorSystemNotReady               =     802,

    /**
     * This error indicates that there is a mismatch between the versions of
     * the display driver and the HGGC driver. Refer to the compatibility documentation
     * for supported versions.
     */
    hggcErrorSystemDriverMismatch         =     803,

    /**
     * This error indicates that the system was upgraded to run with forward compatibility
     * but the visible hardware detected by HGGC does not support this configuration.
     * Refer to the compatibility documentation for the supported hardware matrix or ensure
     * that only supported hardware is visible during initialization via the HGGC_VISIBLE_DEVICES
     * environment variable.
     */
    hggcErrorCompatNotSupportedOnDevice   =     804,

    /**
     * This error indicates that the MPS client failed to connect to the MPS control daemon or the MPS server.
     */
    hggcErrorMpsConnectionFailed          =     805,

    /**
     * This error indicates that the remote procedural call between the MPS server and the MPS client failed.
     */
    hggcErrorMpsRpcFailure                =     806,

    /**
     * This error indicates that the MPS server is not ready to accept new MPS client requests.
     * This error can be returned when the MPS server is in the process of recovering from a fatal failure.
     */
    hggcErrorMpsServerNotReady            =     807,

    /**
     * This error indicates that the hardware resources required to create MPS client have been exhausted.
     */
    hggcErrorMpsMaxClientsReached         =     808,

    /**
     * This error indicates the the hardware resources required to device connections have been exhausted.
     */
    hggcErrorMpsMaxConnectionsReached     =     809,

    /**
     * This error indicates that the MPS client has been terminated by the server. To continue using HGGC, the process must be terminated and relaunched.
     */
    hggcErrorMpsClientTerminated          =     810,

    /**
     * This error indicates, that the program is using HGGC Dynamic Parallelism, but the current configuration, like MPS, does not support it.
     */
    hggcErrorCdpNotSupported              =     811,

    /**
     * This error indicates, that the program contains an unsupported interaction between different versions of HGGC Dynamic Parallelism.
     */
    hggcErrorCdpVersionMismatch           =     812,

    /**
     * The operation is not permitted when the stream is capturing.
     */
    hggcErrorStreamCaptureUnsupported     =    900,

    /**
     * The current capture sequence on the stream has been invalidated due to
     * a previous error.
     */
    hggcErrorStreamCaptureInvalidated     =    901,

    /**
     * The operation would have resulted in a merge of two independent capture
     * sequences.
     */
    hggcErrorStreamCaptureMerge           =    902,

    /**
     * The capture was not initiated in this stream.
     */
    hggcErrorStreamCaptureUnmatched       =    903,

    /**
     * The capture sequence contains a fork that was not joined to the primary
     * stream.
     */
    hggcErrorStreamCaptureUnjoined        =    904,

    /**
     * A dependency would have been created which crosses the capture sequence
     * boundary. Only implicit in-stream ordering dependencies are allowed to
     * cross the boundary.
     */
    hggcErrorStreamCaptureIsolation       =    905,

    /**
     * The operation would have resulted in a disallowed implicit dependency on
     * a current capture sequence from hggcStreamLegacy.
     */
    hggcErrorStreamCaptureImplicit        =    906,

    /**
     * The operation is not permitted on an event which was last recorded in a
     * capturing stream.
     */
    hggcErrorCapturedEvent                =    907,

    /**
     * A stream capture sequence not initiated with the ::hggcStreamCaptureModeRelaxed
     * argument to ::hggcStreamBeginCapture was passed to ::hggcStreamEndCapture in a
     * different thread.
     */
    hggcErrorStreamCaptureWrongThread     =    908,

    /**
     * This indicates that the wait operation has timed out.
     */
    hggcErrorTimeout                      =    909,

    /**
     * This error indicates that the graph update was not performed because it included
     * changes which violated constraints specific to instantiated graph update.
     */
    hggcErrorGraphExecUpdateFailure       =    910,

    /**
     * This indicates that an async error has occurred in a device outside of HGGC.
     * If HGGC was waiting for an external device's signal before consuming shared data,
     * the external device signaled an error indicating that the data is not valid for
     * consumption. This leaves the process in an inconsistent state and any further HGGC
     * work will return the same error. To continue using HGGC, the process must be
     * terminated and relaunched.
     */
    hggcErrorExternalDevice               =    911,

    /**
     * This indicates that a kernel launch error has occurred due to cluster
     * misconfiguration.
     */
    hggcErrorInvalidClusterSize           =    912,

    /**
     * This indicates that the api function is not implemented
     */
    hggcErrorNotImplemented               =    998,

    /**
     * This indicates that an unknown internal error has occurred.
     */
    hggcErrorUnknown                      =    999,
};

/**
 * Channel format kind
 */
enum __device_builtin__ hggcChannelFormatKind
{
    hggcChannelFormatKindSigned                         =   0,      /**< Signed channel format */
    hggcChannelFormatKindUnsigned                       =   1,      /**< Unsigned channel format */
    hggcChannelFormatKindFloat                          =   2,      /**< Float channel format */
    hggcChannelFormatKindNone                           =   3,      /**< No channel format */
    hggcChannelFormatKindNV12                           =   4,      /**< Unsigned 8-bit integers, planar 4:2:0 YUV format */
    hggcChannelFormatKindUnsignedNormalized8X1          =   5,      /**< 1 channel unsigned 8-bit normalized integer */
    hggcChannelFormatKindUnsignedNormalized8X2          =   6,      /**< 2 channel unsigned 8-bit normalized integer */
    hggcChannelFormatKindUnsignedNormalized8X4          =   7,      /**< 4 channel unsigned 8-bit normalized integer */
    hggcChannelFormatKindUnsignedNormalized16X1         =   8,      /**< 1 channel unsigned 16-bit normalized integer */
    hggcChannelFormatKindUnsignedNormalized16X2         =   9,      /**< 2 channel unsigned 16-bit normalized integer */
    hggcChannelFormatKindUnsignedNormalized16X4         =   10,     /**< 4 channel unsigned 16-bit normalized integer */
    hggcChannelFormatKindSignedNormalized8X1            =   11,     /**< 1 channel signed 8-bit normalized integer */
    hggcChannelFormatKindSignedNormalized8X2            =   12,     /**< 2 channel signed 8-bit normalized integer */
    hggcChannelFormatKindSignedNormalized8X4            =   13,     /**< 4 channel signed 8-bit normalized integer */
    hggcChannelFormatKindSignedNormalized16X1           =   14,     /**< 1 channel signed 16-bit normalized integer */
    hggcChannelFormatKindSignedNormalized16X2           =   15,     /**< 2 channel signed 16-bit normalized integer */
    hggcChannelFormatKindSignedNormalized16X4           =   16,     /**< 4 channel signed 16-bit normalized integer */
    hggcChannelFormatKindUnsignedBlockCompressed1       =   17,     /**< 4 channel unsigned normalized block-compressed (BC1 compression) format */
    hggcChannelFormatKindUnsignedBlockCompressed1SRGB   =   18,     /**< 4 channel unsigned normalized block-compressed (BC1 compression) format with sRGB encoding*/
    hggcChannelFormatKindUnsignedBlockCompressed2       =   19,     /**< 4 channel unsigned normalized block-compressed (BC2 compression) format */
    hggcChannelFormatKindUnsignedBlockCompressed2SRGB   =   20,     /**< 4 channel unsigned normalized block-compressed (BC2 compression) format with sRGB encoding */
    hggcChannelFormatKindUnsignedBlockCompressed3       =   21,     /**< 4 channel unsigned normalized block-compressed (BC3 compression) format */
    hggcChannelFormatKindUnsignedBlockCompressed3SRGB   =   22,     /**< 4 channel unsigned normalized block-compressed (BC3 compression) format with sRGB encoding */
    hggcChannelFormatKindUnsignedBlockCompressed4       =   23,     /**< 1 channel unsigned normalized block-compressed (BC4 compression) format */
    hggcChannelFormatKindSignedBlockCompressed4         =   24,     /**< 1 channel signed normalized block-compressed (BC4 compression) format */
    hggcChannelFormatKindUnsignedBlockCompressed5       =   25,     /**< 2 channel unsigned normalized block-compressed (BC5 compression) format */
    hggcChannelFormatKindSignedBlockCompressed5         =   26,     /**< 2 channel signed normalized block-compressed (BC5 compression) format */
    hggcChannelFormatKindUnsignedBlockCompressed6H      =   27,     /**< 3 channel unsigned half-float block-compressed (BC6H compression) format */
    hggcChannelFormatKindSignedBlockCompressed6H        =   28,     /**< 3 channel signed half-float block-compressed (BC6H compression) format */
    hggcChannelFormatKindUnsignedBlockCompressed7       =   29,     /**< 4 channel unsigned normalized block-compressed (BC7 compression) format */
    hggcChannelFormatKindUnsignedBlockCompressed7SRGB   =   30      /**< 4 channel unsigned normalized block-compressed (BC7 compression) format with sRGB encoding */
};

/**
 * HGGC Channel format descriptor
 */
struct __device_builtin__ hggcChannelFormatDesc
{
    int                        x; /**< x */
    int                        y; /**< y */
    int                        z; /**< z */
    int                        w; /**< w */
    enum hggcChannelFormatKind f; /**< Channel format kind */
};

/**
 * HGGC array
 */
typedef struct hggcArray *hggcArray_t;

/**
 * HGGC array (as source copy argument)
 */
typedef const struct hggcArray *hggcArray_const_t;

struct hggcArray;

/**
 * HGGC mipmapped array
 */
typedef struct hggcMipmappedArray *hggcMipmappedArray_t;


/**
 * HGGC mipmapped array (as source argument)
 */
typedef const struct hggcMipmappedArray *hggcMipmappedArray_const_t;

struct hggcMipmappedArray;

/**
 * Indicates that the layered sparse HGGC array or HGGC mipmapped array has a single mip tail region for all layers
 */
#define hggcArraySparsePropertiesSingleMipTail   0x1

/**
 * Sparse HGGC array and HGGC mipmapped array properties
 */
struct __device_builtin__ hggcArraySparseProperties {
    struct {
        unsigned int width;             /**< Tile width in elements */
        unsigned int height;            /**< Tile height in elements */
        unsigned int depth;             /**< Tile depth in elements */
    } tileExtent;
    unsigned int miptailFirstLevel;     /**< First mip level at which the mip tail begins */
    unsigned long long miptailSize;     /**< Total size of the mip tail. */
    unsigned int flags;                 /**< Flags will either be zero or ::hggcArraySparsePropertiesSingleMipTail */
    unsigned int reserved[4];
};

/**
 * HGGC array and HGGC mipmapped array memory requirements
 */
struct __device_builtin__ hggcArrayMemoryRequirements {
    size_t size;                    /**< Total size of the array. */
    size_t alignment;               /**< Alignment necessary for mapping the array. */
    unsigned int reserved[4];
};

/**
 * HGGC memory types
 */
enum __device_builtin__ hggcMemoryType
{
    hggcMemoryTypeUnregistered = 0, /**< Unregistered memory */
    hggcMemoryTypeHost         = 1, /**< Host memory */
    hggcMemoryTypeDevice       = 2, /**< Device memory */
    hggcMemoryTypeManaged      = 3  /**< Managed memory */
};

/**
 * HGGC memory copy types
 */
enum __device_builtin__ hggcMemcpyKind
{
    hggcMemcpyHostToHost          =   0,      /**< Host   -> Host */
    hggcMemcpyHostToDevice        =   1,      /**< Host   -> Device */
    hggcMemcpyDeviceToHost        =   2,      /**< Device -> Host */
    hggcMemcpyDeviceToDevice      =   3,      /**< Device -> Device */
    hggcMemcpyDefault             =   4       /**< Direction of the transfer is inferred from the pointer values. Requires unified virtual addressing */
};

/**
 * HGGC Pitched memory pointer
 *
 * \sa ::make_hggcPitchedPtr
 */
struct __device_builtin__ hggcPitchedPtr
{
    void   *ptr;        /**< Pointer to allocated memory */
    size_t  pitch;      /**< Pitch of allocated memory in bytes */
    size_t  xsize;      /**< Logical width of allocation in elements */
    size_t  ysize;      /**< Logical height of allocation in elements */
};

/**
 * HGGC extent
 *
 * \sa ::make_hggcExtent
 */
struct __device_builtin__ hggcExtent
{
    size_t width;     /**< Width in elements when referring to array memory, in bytes when referring to linear memory */
    size_t height;    /**< Height in elements */
    size_t depth;     /**< Depth in elements */
};

/**
 * HGGC 3D position
 *
 * \sa ::make_hggcPos
 */
struct __device_builtin__ hggcPos
{
    size_t x;     /**< x */
    size_t y;     /**< y */
    size_t z;     /**< z */
};

/**
 * HGGC 3D memory copying parameters
 */
struct __device_builtin__ hggcMemcpy3DParms
{
    hggcArray_t            srcArray;  /**< Source memory address */
    struct hggcPos         srcPos;    /**< Source position offset */
    struct hggcPitchedPtr  srcPtr;    /**< Pitched source memory address */

    hggcArray_t            dstArray;  /**< Destination memory address */
    struct hggcPos         dstPos;    /**< Destination position offset */
    struct hggcPitchedPtr  dstPtr;    /**< Pitched destination memory address */

    struct hggcExtent      extent;    /**< Requested memory copy size */
    enum hggcMemcpyKind    kind;      /**< Type of transfer */
};

/**
 * Memcpy node parameters
 */
struct __device_builtin__ hggcMemcpyNodeParams {
    int flags;                            /**< Must be zero */
    int reserved[3];                      /**< Must be zero */
    struct hggcMemcpy3DParms copyParams;  /**< Parameters for the memory copy */
};

/**
 * HGGC 3D cross-device memory copying parameters
 */
struct __device_builtin__ hggcMemcpy3DPeerParms
{
    hggcArray_t            srcArray;  /**< Source memory address */
    struct hggcPos         srcPos;    /**< Source position offset */
    struct hggcPitchedPtr  srcPtr;    /**< Pitched source memory address */
    int                    srcDevice; /**< Source device */

    hggcArray_t            dstArray;  /**< Destination memory address */
    struct hggcPos         dstPos;    /**< Destination position offset */
    struct hggcPitchedPtr  dstPtr;    /**< Pitched destination memory address */
    int                    dstDevice; /**< Destination device */

    struct hggcExtent      extent;    /**< Requested memory copy size */
};

/**
 * HGGC Memset node parameters
 */
struct __device_builtin__  hggcMemsetParams {
    void *dst;                              /**< Destination device pointer */
    size_t pitch;                           /**< Pitch of destination device pointer. Unused if height is 1 */
    unsigned int value;                     /**< Value to be set */
    unsigned int elementSize;               /**< Size of each element in bytes. Must be 1, 2, or 4. */
    size_t width;                           /**< Width in bytes, of the row */
    size_t height;                          /**< Number of rows */
};

/**
 * HGGC Memset node parameters
 */
struct __device_builtin__  hggcMemsetParamsV2 {
    void *dst;                              /**< Destination device pointer */
    size_t pitch;                           /**< Pitch of destination device pointer. Unused if height is 1 */
    unsigned int value;                     /**< Value to be set */
    unsigned int elementSize;               /**< Size of each element in bytes. Must be 1, 2, or 4. */
    size_t width;                           /**< Width of the row in elements */
    size_t height;                          /**< Number of rows */
};

/**
 * Specifies performance hint with ::hggcAccessPolicyWindow for hitProp and missProp members.
 */
enum __device_builtin__  hggcAccessProperty {
    hggcAccessPropertyNormal = 0,        /**< Normal cache persistence. */
    hggcAccessPropertyStreaming = 1,     /**< Streaming access is less likely to persit from cache. */
    hggcAccessPropertyLlcPersisting = 2, /**< Persisting access is more likely to persist in LLC cache.*/
    hggcAccessPropertyL2Persisting = 3,  /**< Persisting access is more likely to persist in L2 cache.*/
};

/**
 * Specifies an access policy for a window, a contiguous extent of memory
 * beginning at base_ptr and ending at base_ptr + num_bytes.
 * Partition into many segments and assign segments such that.
 * sum of "hit segments" / window == approx. ratio.
 * sum of "miss segments" / window == approx 1-ratio.
 * Segments and ratio specifications are fitted to the capabilities of
 * the architecture.
 * Accesses in a hit segment apply the hitProp access policy.
 * Accesses in a miss segment apply the missProp access policy.
 */
struct __device_builtin__ hggcAccessPolicyWindow {
    void *base_ptr;                     /**< Starting address of the access policy window. HGGC driver may align it. */
    size_t num_bytes;                   /**< Size in bytes of the window policy. HGGC driver may restrict the maximum size and alignment. */
    float hitRatio;                     /**< hitRatio specifies percentage of lines assigned hitProp, rest are assigned missProp. */
    enum hggcAccessProperty hitProp;    /**< ::HGaccessProperty set for hit. */
    enum hggcAccessProperty missProp;   /**< ::HGaccessProperty set for miss. Must be either NORMAL or STREAMING. */
};

#ifdef _WIN32
#define HGGCRT_CB __stdcall
#else
#define HGGCRT_CB
#endif

/**
 * HGGC host function
 * \param userData Argument value passed to the function
 */
typedef void (HGGCRT_CB *hggcHostFn_t)(void *userData);

/**
 * HGGC host node parameters
 */
struct __device_builtin__ hggcHostNodeParams {
    hggcHostFn_t fn;    /**< The function to call when the node executes */
    void* userData; /**< Argument to pass to the function */
};

/**
 * HGGC host node parameters
 */
struct __device_builtin__ hggcHostNodeParamsV2 {
    hggcHostFn_t fn;    /**< The function to call when the node executes */
    void* userData; /**< Argument to pass to the function */
};

/**
 * Possible stream capture statuses returned by ::hggcStreamIsCapturing
 */
enum __device_builtin__ hggcStreamCaptureStatus {
    hggcStreamCaptureStatusNone        = 0, /**< Stream is not capturing */
    hggcStreamCaptureStatusActive      = 1, /**< Stream is actively capturing */
    hggcStreamCaptureStatusInvalidated = 2  /**< Stream is part of a capture sequence that
                                                   has been invalidated, but not terminated */
};

/**
 * Possible modes for stream capture thread interactions. For more details see
 * ::hggcStreamBeginCapture and ::hggcThreadExchangeStreamCaptureMode
 */
enum __device_builtin__ hggcStreamCaptureMode {
    hggcStreamCaptureModeGlobal      = 0,
    hggcStreamCaptureModeThreadLocal = 1,
    hggcStreamCaptureModeRelaxed     = 2
};

enum __device_builtin__ hggcSynchronizationPolicy {
    hggcSyncPolicyAuto = 1,
    hggcSyncPolicySpin = 2,
    hggcSyncPolicyYield = 3,
    hggcSyncPolicyBlockingSync = 4
};

/**
 * Cluster scheduling policies. These may be passed to ::hggcFuncSetAttribute
 */
enum __device_builtin__ hggcClusterSchedulingPolicy {
    hggcClusterSchedulingPolicyDefault       = 0, /**< the default policy */
    hggcClusterSchedulingPolicySpread        = 1, /**< spread the blocks within a cluster to the SMs */
    hggcClusterSchedulingPolicyLoadBalancing = 2  /**< allow the hardware to load-balance the blocks in a cluster to the SMs */
};

/**
 * Flags for ::hggcStreamUpdateCaptureDependencies
 */
enum __device_builtin__ hggcStreamUpdateCaptureDependenciesFlags {
    hggcStreamAddCaptureDependencies = 0x0, /**< Add new nodes to the dependency set */
    hggcStreamSetCaptureDependencies = 0x1  /**< Replace the dependency set with the new nodes */
};

/**
 * Flags for user objects for graphs
 */
enum __device_builtin__ hggcUserObjectFlags {
    hggcUserObjectNoDestructorSync = 0x1  /**< Indicates the destructor execution is not synchronized by any HGGC handle. */
};

/**
 * Flags for retaining user object references for graphs
 */
enum __device_builtin__ hggcUserObjectRetainFlags {
    hggcGraphUserObjectMove = 0x1  /**< Transfer references from the caller rather than creating new references. */
};

/**
 * HGGC graphics interop resource
 */
struct hggcGraphicsResource;

/**
 * HGGC graphics interop register flags
 */
enum __device_builtin__ hggcGraphicsRegisterFlags
{
    hggcGraphicsRegisterFlagsNone             = 0,  /**< Default */
    hggcGraphicsRegisterFlagsReadOnly         = 1,  /**< HGGC will not write to this resource */
    hggcGraphicsRegisterFlagsWriteDiscard     = 2,  /**< HGGC will only write to and will not read from this resource */
    hggcGraphicsRegisterFlagsSurfaceLoadStore = 4,  /**< HGGC will bind this resource to a surface reference */
    hggcGraphicsRegisterFlagsTextureGather    = 8   /**< HGGC will perform texture gather operations on this resource */
};

/**
 * HGGC graphics interop map flags
 */
enum __device_builtin__ hggcGraphicsMapFlags
{
    hggcGraphicsMapFlagsNone         = 0,  /**< Default; Assume resource can be read/written */
    hggcGraphicsMapFlagsReadOnly     = 1,  /**< HGGC will not write to this resource */
    hggcGraphicsMapFlagsWriteDiscard = 2   /**< HGGC will only write to and will not read from this resource */
};

/**
 * HGGC graphics interop array indices for cube maps
 */
enum __device_builtin__ hggcGraphicsCubeFace
{
    hggcGraphicsCubeFacePositiveX = 0x00, /**< Positive X face of cubemap */
    hggcGraphicsCubeFaceNegativeX = 0x01, /**< Negative X face of cubemap */
    hggcGraphicsCubeFacePositiveY = 0x02, /**< Positive Y face of cubemap */
    hggcGraphicsCubeFaceNegativeY = 0x03, /**< Negative Y face of cubemap */
    hggcGraphicsCubeFacePositiveZ = 0x04, /**< Positive Z face of cubemap */
    hggcGraphicsCubeFaceNegativeZ = 0x05  /**< Negative Z face of cubemap */
};

/**
 * HGGC resource types
 */
enum __device_builtin__ hggcResourceType
{
    hggcResourceTypeArray          = 0x00, /**< Array resource */
    hggcResourceTypeMipmappedArray = 0x01, /**< Mipmapped array resource */
    hggcResourceTypeLinear         = 0x02, /**< Linear resource */
    hggcResourceTypePitch2D        = 0x03  /**< Pitch 2D resource */
};

/**
 * HGGC texture resource view formats
 */
enum __device_builtin__ hggcResourceViewFormat
{
    hggcResViewFormatNone                      = 0x00, /**< No resource view format (use underlying resource format) */
    hggcResViewFormatUnsignedChar1             = 0x01, /**< 1 channel unsigned 8-bit integers */
    hggcResViewFormatUnsignedChar2             = 0x02, /**< 2 channel unsigned 8-bit integers */
    hggcResViewFormatUnsignedChar4             = 0x03, /**< 4 channel unsigned 8-bit integers */
    hggcResViewFormatSignedChar1               = 0x04, /**< 1 channel signed 8-bit integers */
    hggcResViewFormatSignedChar2               = 0x05, /**< 2 channel signed 8-bit integers */
    hggcResViewFormatSignedChar4               = 0x06, /**< 4 channel signed 8-bit integers */
    hggcResViewFormatUnsignedShort1            = 0x07, /**< 1 channel unsigned 16-bit integers */
    hggcResViewFormatUnsignedShort2            = 0x08, /**< 2 channel unsigned 16-bit integers */
    hggcResViewFormatUnsignedShort4            = 0x09, /**< 4 channel unsigned 16-bit integers */
    hggcResViewFormatSignedShort1              = 0x0a, /**< 1 channel signed 16-bit integers */
    hggcResViewFormatSignedShort2              = 0x0b, /**< 2 channel signed 16-bit integers */
    hggcResViewFormatSignedShort4              = 0x0c, /**< 4 channel signed 16-bit integers */
    hggcResViewFormatUnsignedInt1              = 0x0d, /**< 1 channel unsigned 32-bit integers */
    hggcResViewFormatUnsignedInt2              = 0x0e, /**< 2 channel unsigned 32-bit integers */
    hggcResViewFormatUnsignedInt4              = 0x0f, /**< 4 channel unsigned 32-bit integers */
    hggcResViewFormatSignedInt1                = 0x10, /**< 1 channel signed 32-bit integers */
    hggcResViewFormatSignedInt2                = 0x11, /**< 2 channel signed 32-bit integers */
    hggcResViewFormatSignedInt4                = 0x12, /**< 4 channel signed 32-bit integers */
    hggcResViewFormatHalf1                     = 0x13, /**< 1 channel 16-bit floating point */
    hggcResViewFormatHalf2                     = 0x14, /**< 2 channel 16-bit floating point */
    hggcResViewFormatHalf4                     = 0x15, /**< 4 channel 16-bit floating point */
    hggcResViewFormatFloat1                    = 0x16, /**< 1 channel 32-bit floating point */
    hggcResViewFormatFloat2                    = 0x17, /**< 2 channel 32-bit floating point */
    hggcResViewFormatFloat4                    = 0x18, /**< 4 channel 32-bit floating point */
    hggcResViewFormatUnsignedBlockCompressed1  = 0x19, /**< Block compressed 1 */
    hggcResViewFormatUnsignedBlockCompressed2  = 0x1a, /**< Block compressed 2 */
    hggcResViewFormatUnsignedBlockCompressed3  = 0x1b, /**< Block compressed 3 */
    hggcResViewFormatUnsignedBlockCompressed4  = 0x1c, /**< Block compressed 4 unsigned */
    hggcResViewFormatSignedBlockCompressed4    = 0x1d, /**< Block compressed 4 signed */
    hggcResViewFormatUnsignedBlockCompressed5  = 0x1e, /**< Block compressed 5 unsigned */
    hggcResViewFormatSignedBlockCompressed5    = 0x1f, /**< Block compressed 5 signed */
    hggcResViewFormatUnsignedBlockCompressed6H = 0x20, /**< Block compressed 6 unsigned half-float */
    hggcResViewFormatSignedBlockCompressed6H   = 0x21, /**< Block compressed 6 signed half-float */
    hggcResViewFormatUnsignedBlockCompressed7  = 0x22  /**< Block compressed 7 */
};

/**
 * HGGC resource descriptor
 */
struct __device_builtin__ hggcResourceDesc {
    enum hggcResourceType resType;             /**< Resource type */

    union {
        struct {
            hggcArray_t array;                 /**< HGGC array */
        } array;
        struct {
            hggcMipmappedArray_t mipmap;       /**< HGGC mipmapped array */
        } mipmap;
        struct {
            void *devPtr;                      /**< Device pointer */
            struct hggcChannelFormatDesc desc; /**< Channel descriptor */
            size_t sizeInBytes;                /**< Size in bytes */
        } linear;
        struct {
            void *devPtr;                      /**< Device pointer */
            struct hggcChannelFormatDesc desc; /**< Channel descriptor */
            size_t width;                      /**< Width of the array in elements */
            size_t height;                     /**< Height of the array in elements */
            size_t pitchInBytes;               /**< Pitch between two rows in bytes */
        } pitch2D;
    } res;
};

/**
 * HGGC resource view descriptor
 */
struct __device_builtin__ hggcResourceViewDesc
{
    enum hggcResourceViewFormat format;           /**< Resource view format */
    size_t                      width;            /**< Width of the resource view */
    size_t                      height;           /**< Height of the resource view */
    size_t                      depth;            /**< Depth of the resource view */
    unsigned int                firstMipmapLevel; /**< First defined mipmap level */
    unsigned int                lastMipmapLevel;  /**< Last defined mipmap level */
    unsigned int                firstLayer;       /**< First layer index */
    unsigned int                lastLayer;        /**< Last layer index */
};

/**
 * HGGC pointer attributes
 */
struct __device_builtin__ hggcPointerAttributes
{
    /**
     * The type of memory - ::hggcMemoryTypeUnregistered, ::hggcMemoryTypeHost,
     * ::hggcMemoryTypeDevice or ::hggcMemoryTypeManaged.
     */
    enum hggcMemoryType type;

    /**
     * The device against which the memory was allocated or registered.
     * If the memory type is ::hggcMemoryTypeDevice then this identifies
     * the device on which the memory referred physically resides.  If
     * the memory type is ::hggcMemoryTypeHost or::hggcMemoryTypeManaged then
     * this identifies the device which was current when the memory was allocated
     * or registered (and if that device is deinitialized then this allocation
     * will vanish with that device's state).
     */
    int device;

    /**
     * The address which may be dereferenced on the current device to access
     * the memory or NULL if no such address exists.
     */
    void *devicePointer;

    /**
     * The address which may be dereferenced on the host to access the
     * memory or NULL if no such address exists.
     *
     * \note HGGC doesn't check if unregistered memory is allocated so this field
     * may contain invalid pointer if an invalid pointer has been passed to HGGC.
     */
    void *hostPointer;
};

/**
 * HGGC function attributes
 */
struct __device_builtin__ hggcFuncAttributes
{
   /**
    * The size in bytes of statically-allocated shared memory per block
    * required by this function. This does not include dynamically-allocated
    * shared memory requested by the user at runtime.
    */
   size_t sharedSizeBytes;

   /**
    * The size in bytes of user-allocated constant memory required by this
    * function.
    */
   size_t constSizeBytes;

   /**
    * The size in bytes of local memory used by each thread of this function.
    */
   size_t localSizeBytes;

   /**
    * The maximum number of threads per block, beyond which a launch of the
    * function would fail. This number depends on both the function and the
    * device on which the function is currently loaded.
    */
   int maxThreadsPerBlock;

   /**
    * The number of registers used by each thread of this function.
    */
   int numRegs;

   /**
    * The ASM virtual architecture version for which the function was
    * compiled. This value is the major ASM version * 10 + the minor ASM
    * version, so a ASM version 1.3 function would return the value 13.
    */
   int ptxVersion;

   /**
    * The binary architecture version for which the function was compiled.
    * This value is the major binary version * 10 + the minor binary version,
    * so a binary version 1.3 function would return the value 13.
    */
   int binaryVersion;

   /**
    * The attribute to indicate whether the function has been compiled with
    * user specified option "-Xptxas --dlcm=ca" set.
    */
   int cacheModeCA;

   /**
    * The maximum size in bytes of dynamic shared memory per block for
    * this function. Any launch must have a dynamic shared memory size
    * smaller than this value.
    */
   int maxDynamicSharedSizeBytes;

   /**
    * On devices where the L1 cache and shared memory use the same hardware resources,
    * this sets the shared memory carveout preference, in percent of the maximum shared memory.
    * Refer to ::hggcDevAttrMaxSharedMemoryPerMultiprocessor.
    * This is only a hint, and the driver can choose a different ratio if required to execute the function.
    * See ::hggcFuncSetAttribute
    */
   int preferredShmemCarveout;

   /**
    * If this attribute is set, the kernel must launch with a valid cluster dimension
    * specified.
    */
   int clusterDimMustBeSet;

   /**
    * The required cluster width/height/depth in blocks. The values must either
    * all be 0 or all be positive. The validity of the cluster dimensions is
    * otherwise checked at launch time.
    *
    * If the value is set during compile time, it cannot be set at runtime.
    * Setting it at runtime should return hggcErrorNotPermitted.
    * See ::hggcFuncSetAttribute
    */
   int requiredClusterWidth;
   int requiredClusterHeight;
   int requiredClusterDepth;

   /**
    * The block scheduling policy of a function.
    * See ::hggcFuncSetAttribute
    */
   int clusterSchedulingPolicyPreference;

   /**
    * Whether the function can be launched with non-portable cluster size. 1 is
    * allowed, 0 is disallowed. A non-portable cluster size may only function
    * on the specific SKUs the program is tested on. The launch might fail if
    * the program is run on a different hardware platform.
    *
    * HGGC API provides ::hggcOccupancyMaxActiveClusters to assist with checking
    * whether the desired size can be launched on the current device.
    *
    * Portable Cluster Size
    *
    * A portable cluster size is guaranteed to be functional on all compute
    * capabilities higher than the target compute capability. The portable
    * cluster size for sm_90 is 8 blocks per cluster. This value may increase
    * for future compute capabilities.
    *
    * The specific hardware unit may support higher cluster sizes that’s not
    * guaranteed to be portable.
    * See ::hggcFuncSetAttribute
    */
   int nonPortableClusterSizeAllowed;

   /**
    * Reserved for future use.
    */
   int reserved[16];
};

/**
 * HGGC function attributes that can be set using ::hggcFuncSetAttribute
 */
union __device_builtin__ hggcDispatchStrategy {
    struct {
        unsigned int        disp_mode            : 1;
        unsigned int        jump_dim             : 1;
        unsigned int        onebatch_per_ce      : 1;
        unsigned int        skew_en              : 1;
        unsigned int        tb_per_cu            : 4;
        unsigned int        traverse_y_step      : 7;
        unsigned int        rsvd_15              : 1;
        unsigned int        traverse_stride_width : 7;
        unsigned int        rsvd_23              : 1;
        unsigned int        wait_en              : 1;
        unsigned int        rsvd_31_25           : 7;
    } bits;
    unsigned int            val;
};

union __device_builtin__ hggcDispatchMask {
    struct {
        unsigned int        ce_mask              : 18;
        unsigned int        rsvd_27_18           : 10;
        unsigned int        cu_mask              : 4;
    } bits;
    unsigned int            val;
};

/**
 * HGGC function attributes that can be set using ::hggcFuncSetAttribute
 */
enum __device_builtin__ hggcFuncAttribute
{
    hggcFuncAttributeMaxDynamicSharedMemorySize = 8, /**< Maximum dynamic shared memory size */
    hggcFuncAttributePreferredSharedMemoryCarveout = 9, /**< Preferred shared memory-L1 cache split */
    hggcFuncAttributeClusterDimMustBeSet = 10, /**< Indicator to enforce valid cluster dimension specification on kernel launch */
    hggcFuncAttributeRequiredClusterWidth = 11, /**< Required cluster width */
    hggcFuncAttributeRequiredClusterHeight = 12, /**< Required cluster height */
    hggcFuncAttributeRequiredClusterDepth = 13, /**< Required cluster depth */
    hggcFuncAttributeNonPortableClusterSizeAllowed = 14, /**< Whether non-portable cluster scheduling policy is supported */
    hggcFuncAttributeClusterSchedulingPolicyPreference = 15, /**< Required cluster scheduling policy preference */
    hggcFuncAttributeDispatchStrategy   = 128, /**< Dispatch Strategy */
    hggcFuncAttributeBlockAgeEn         = 129, /* block age priority when scheduling warps*/
    hggcFuncAttributeDispatchMask       = 130, /* Dispatch mask*/
    hggcFuncAttributeMax
};

/**
 * HGGC function cache configurations
 */
enum __device_builtin__ hggcFuncCache
{
    hggcFuncCachePreferNone   = 0,    /**< Default function cache configuration, no preference */
    hggcFuncCachePreferShared = 1,    /**< Prefer larger shared memory and smaller L1 cache  */
    hggcFuncCachePreferL1     = 2,    /**< Prefer larger L1 cache and smaller shared memory */
    hggcFuncCachePreferEqual  = 3     /**< Prefer equal size L1 cache and shared memory */
};

/**
 * HGGC shared memory configuration
 */

enum __device_builtin__ hggcSharedMemConfig
{
    hggcSharedMemBankSizeDefault   = 0,
    hggcSharedMemBankSizeFourByte  = 1,
    hggcSharedMemBankSizeEightByte = 2
};

/**
 * Shared memory carveout configurations. These may be passed to hggcFuncSetAttribute
 */
enum __device_builtin__ hggcSharedCarveout {
    hggcSharedmemCarveoutDefault      = -1,  /**< No preference for shared memory or L1 (default) */
    hggcSharedmemCarveoutMaxShared    = 100, /**< Prefer maximum available shared memory, minimum L1 cache */
    hggcSharedmemCarveoutMaxL1        = 0    /**< Prefer maximum available L1 cache, minimum shared memory */
};

/**
 * HGGC device compute modes
 */
enum __device_builtin__ hggcComputeMode
{
    hggcComputeModeDefault          = 0,  /**< Default compute mode (Multiple threads can use ::hggcSetDevice() with this device) */
    hggcComputeModeExclusive        = 1,  /**< Compute-exclusive-thread mode (Only one thread in one process will be able to use ::hggcSetDevice() with this device) */
    hggcComputeModeProhibited       = 2,  /**< Compute-prohibited mode (No threads can use ::hggcSetDevice() with this device) */
    hggcComputeModeExclusiveProcess = 3   /**< Compute-exclusive-process mode (Many threads in one process will be able to use ::hggcSetDevice() with this device) */
};

/**
 * HGGC Limits
 */
enum __device_builtin__ hggcLimit
{
    hggcLimitStackSize                    = 0x00, /**< GPU thread stack size */
    hggcLimitPrintfFifoSize               = 0x01, /**< GPU printf FIFO size */
    hggcLimitMallocHeapSize               = 0x02, /**< GPU malloc heap size */
    hggcLimitDevRuntimeSyncDepth          = 0x03, /**< GPU device runtime synchronize depth */
    hggcLimitDevRuntimePendingLaunchCount = 0x04, /**< GPU device runtime pending launch count */
    hggcLimitMaxL2FetchGranularity        = 0x05, /**< A value between 0 and 128 that indicates the maximum fetch granularity of L2 (in Bytes). This is a hint */
    hggcLimitPersistingL2CacheSize        = 0x06  /**< A size in bytes for L2 persisting lines cache size */
};

/**
 * HGGC Memory Advise values
 */
enum __device_builtin__ hggcMemoryAdvise
{
    hggcMemAdviseSetReadMostly          = 1, /**< Data will mostly be read and only occassionally be written to */
    hggcMemAdviseUnsetReadMostly        = 2, /**< Undo the effect of ::hggcMemAdviseSetReadMostly */
    hggcMemAdviseSetPreferredLocation   = 3, /**< Set the preferred location for the data as the specified device */
    hggcMemAdviseUnsetPreferredLocation = 4, /**< Clear the preferred location for the data */
    hggcMemAdviseSetAccessedBy          = 5, /**< Data will be accessed by the specified device, so prevent page faults as much as possible */
    hggcMemAdviseUnsetAccessedBy        = 6  /**< Let the Unified Memory subsystem decide on the page faulting policy for the specified device */
};

/**
 * HGGC range attributes
 */
enum __device_builtin__ hggcMemRangeAttribute
{
    hggcMemRangeAttributeReadMostly           = 1, /**< Whether the range will mostly be read and only occassionally be written to */
    hggcMemRangeAttributePreferredLocation    = 2, /**< The preferred location of the range */
    hggcMemRangeAttributeAccessedBy           = 3, /**< Memory range has ::hggcMemAdviseSetAccessedBy set for specified device */
    hggcMemRangeAttributeLastPrefetchLocation = 4  /**< The last location to which the range was prefetched */
    , hggcMemRangeAttributePreferredLocationType    = 5  /**< The preferred location type of the range */
    , hggcMemRangeAttributePreferredLocationId      = 6  /**< The preferred location id of the range */
    , hggcMemRangeAttributeLastPrefetchLocationType = 7  /**< The last location type to which the range was prefetched */
    , hggcMemRangeAttributeLastPrefetchLocationId   = 8  /**< The last location id to which the range was prefetched */
};

/**
 * HGGC GPUDirect RDMA flush writes APIs supported on the device
 */
enum __device_builtin__ hggcFlushGPUDirectRDMAWritesOptions {
    hggcFlushGPUDirectRDMAWritesOptionHost   = 1<<0, /**< ::hggcDeviceFlushGPUDirectRDMAWrites() and its HGGC Driver API counterpart are supported on the device. */
    hggcFlushGPUDirectRDMAWritesOptionMemOps = 1<<1  /**< The ::CU_STREAM_WAIT_VALUE_FLUSH flag and the ::CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES MemOp are supported on the HGGC device. */
};

/**
 * HGGC GPUDirect RDMA flush writes ordering features of the device
 */
enum __device_builtin__ hggcGPUDirectRDMAWritesOrdering {
    hggcGPUDirectRDMAWritesOrderingNone       = 0,   /**< The device does not natively support ordering of GPUDirect RDMA writes. ::hggcFlushGPUDirectRDMAWrites() can be leveraged if supported. */
    hggcGPUDirectRDMAWritesOrderingOwner      = 100, /**< Natively, the device can consistently consume GPUDirect RDMA writes, although other HGGC devices may not. */
    hggcGPUDirectRDMAWritesOrderingAllDevices = 200  /**< Any HGGC device in the system can consistently consume GPUDirect RDMA writes to this device. */
};

/**
 * HGGC GPUDirect RDMA flush writes scopes
 */
enum __device_builtin__ hggcFlushGPUDirectRDMAWritesScope {
    hggcFlushGPUDirectRDMAWritesToOwner      = 100, /**< Blocks until remote writes are visible to the HGGC device context owning the data. */
    hggcFlushGPUDirectRDMAWritesToAllDevices = 200  /**< Blocks until remote writes are visible to all HGGC device contexts. */
};

/**
 * HGGC GPUDirect RDMA flush writes targets
 */
enum __device_builtin__ hggcFlushGPUDirectRDMAWritesTarget {
    hggcFlushGPUDirectRDMAWritesTargetCurrentDevice /**< Sets the target for ::hggcDeviceFlushGPUDirectRDMAWrites() to the currently active HGGC device context. */
};

/**
 * HGGC Profiler Output modes
 */
enum __device_builtin__ hggcOutputMode
{
    hggcKeyValuePair    = 0x00, /**< Output mode Key-Value pair format. */
    hggcCSV             = 0x01  /**< Output mode Comma separated values format. */
};

/**
 * HGGC device attributes
 */
enum __device_builtin__ hggcDeviceAttr
{
    hggcDevAttrMaxThreadsPerBlock             = 1,  /**< Maximum number of threads per block */
    hggcDevAttrMaxBlockDimX                   = 2,  /**< Maximum block dimension X */
    hggcDevAttrMaxBlockDimY                   = 3,  /**< Maximum block dimension Y */
    hggcDevAttrMaxBlockDimZ                   = 4,  /**< Maximum block dimension Z */
    hggcDevAttrMaxGridDimX                    = 5,  /**< Maximum grid dimension X */
    hggcDevAttrMaxGridDimY                    = 6,  /**< Maximum grid dimension Y */
    hggcDevAttrMaxGridDimZ                    = 7,  /**< Maximum grid dimension Z */
    hggcDevAttrMaxSharedMemoryPerBlock        = 8,  /**< Maximum shared memory available per block in bytes */
    hggcDevAttrTotalConstantMemory            = 9,  /**< Memory available on device for __constant__ variables in a HGGC C kernel in bytes */
    hggcDevAttrWarpSize                       = 10, /**< Warp size in threads */
    hggcDevAttrMaxPitch                       = 11, /**< Maximum pitch in bytes allowed by memory copies */
    hggcDevAttrMaxRegistersPerBlock           = 12, /**< Maximum number of 32-bit registers available per block */
    hggcDevAttrClockRate                      = 13, /**< Peak clock frequency in kilohertz */
    hggcDevAttrTextureAlignment               = 14, /**< Alignment requirement for textures */
    hggcDevAttrGpuOverlap                     = 15, /**< Device can possibly copy memory and execute a kernel concurrently */
    hggcDevAttrMultiProcessorCount            = 16, /**< Number of multiprocessors on device */
    hggcDevAttrKernelExecTimeout              = 17, /**< Specifies whether there is a run time limit on kernels */
    hggcDevAttrIntegrated                     = 18, /**< Device is integrated with host memory */
    hggcDevAttrCanMapHostMemory               = 19, /**< Device can map host memory into HGGC address space */
    hggcDevAttrComputeMode                    = 20, /**< Compute mode (See ::hggcComputeMode for details) */
    hggcDevAttrMaxTexture1DWidth              = 21, /**< Maximum 1D texture width */
    hggcDevAttrMaxTexture2DWidth              = 22, /**< Maximum 2D texture width */
    hggcDevAttrMaxTexture2DHeight             = 23, /**< Maximum 2D texture height */
    hggcDevAttrMaxTexture3DWidth              = 24, /**< Maximum 3D texture width */
    hggcDevAttrMaxTexture3DHeight             = 25, /**< Maximum 3D texture height */
    hggcDevAttrMaxTexture3DDepth              = 26, /**< Maximum 3D texture depth */
    hggcDevAttrMaxTexture2DLayeredWidth       = 27, /**< Maximum 2D layered texture width */
    hggcDevAttrMaxTexture2DLayeredHeight      = 28, /**< Maximum 2D layered texture height */
    hggcDevAttrMaxTexture2DLayeredLayers      = 29, /**< Maximum layers in a 2D layered texture */
    hggcDevAttrSurfaceAlignment               = 30, /**< Alignment requirement for surfaces */
    hggcDevAttrConcurrentKernels              = 31, /**< Device can possibly execute multiple kernels concurrently */
    hggcDevAttrEccEnabled                     = 32, /**< Device has ECC support enabled */
    hggcDevAttrPciBusId                       = 33, /**< PCI bus ID of the device */
    hggcDevAttrPciDeviceId                    = 34, /**< PCI device ID of the device */
    hggcDevAttrTccDriver                      = 35, /**< Device is using TCC driver model */
    hggcDevAttrMemoryClockRate                = 36, /**< Peak memory clock frequency in kilohertz */
    hggcDevAttrGlobalMemoryBusWidth           = 37, /**< Global memory bus width in bits */
    hggcDevAttrL2CacheSize                    = 38, /**< Size of L2 cache in bytes */
    hggcDevAttrMaxThreadsPerMultiProcessor    = 39, /**< Maximum resident threads per multiprocessor */
    hggcDevAttrAsyncEngineCount               = 40, /**< Number of asynchronous engines */
    hggcDevAttrUnifiedAddressing              = 41, /**< Device shares a unified address space with the host */
    hggcDevAttrMaxTexture1DLayeredWidth       = 42, /**< Maximum 1D layered texture width */
    hggcDevAttrMaxTexture1DLayeredLayers      = 43, /**< Maximum layers in a 1D layered texture */
    hggcDevAttrMaxTexture2DGatherWidth        = 45, /**< Maximum 2D texture width if hggcArrayTextureGather is set */
    hggcDevAttrMaxTexture2DGatherHeight       = 46, /**< Maximum 2D texture height if hggcArrayTextureGather is set */
    hggcDevAttrMaxTexture3DWidthAlt           = 47, /**< Alternate maximum 3D texture width */
    hggcDevAttrMaxTexture3DHeightAlt          = 48, /**< Alternate maximum 3D texture height */
    hggcDevAttrMaxTexture3DDepthAlt           = 49, /**< Alternate maximum 3D texture depth */
    hggcDevAttrPciDomainId                    = 50, /**< PCI domain ID of the device */
    hggcDevAttrTexturePitchAlignment          = 51, /**< Pitch alignment requirement for textures */
    hggcDevAttrMaxTextureCubemapWidth         = 52, /**< Maximum cubemap texture width/height */
    hggcDevAttrMaxTextureCubemapLayeredWidth  = 53, /**< Maximum cubemap layered texture width/height */
    hggcDevAttrMaxTextureCubemapLayeredLayers = 54, /**< Maximum layers in a cubemap layered texture */
    hggcDevAttrMaxSurface1DWidth              = 55, /**< Maximum 1D surface width */
    hggcDevAttrMaxSurface2DWidth              = 56, /**< Maximum 2D surface width */
    hggcDevAttrMaxSurface2DHeight             = 57, /**< Maximum 2D surface height */
    hggcDevAttrMaxSurface3DWidth              = 58, /**< Maximum 3D surface width */
    hggcDevAttrMaxSurface3DHeight             = 59, /**< Maximum 3D surface height */
    hggcDevAttrMaxSurface3DDepth              = 60, /**< Maximum 3D surface depth */
    hggcDevAttrMaxSurface1DLayeredWidth       = 61, /**< Maximum 1D layered surface width */
    hggcDevAttrMaxSurface1DLayeredLayers      = 62, /**< Maximum layers in a 1D layered surface */
    hggcDevAttrMaxSurface2DLayeredWidth       = 63, /**< Maximum 2D layered surface width */
    hggcDevAttrMaxSurface2DLayeredHeight      = 64, /**< Maximum 2D layered surface height */
    hggcDevAttrMaxSurface2DLayeredLayers      = 65, /**< Maximum layers in a 2D layered surface */
    hggcDevAttrMaxSurfaceCubemapWidth         = 66, /**< Maximum cubemap surface width */
    hggcDevAttrMaxSurfaceCubemapLayeredWidth  = 67, /**< Maximum cubemap layered surface width */
    hggcDevAttrMaxSurfaceCubemapLayeredLayers = 68, /**< Maximum layers in a cubemap layered surface */
    hggcDevAttrMaxTexture1DLinearWidth        = 69, /**< Maximum 1D linear texture width */
    hggcDevAttrMaxTexture2DLinearWidth        = 70, /**< Maximum 2D linear texture width */
    hggcDevAttrMaxTexture2DLinearHeight       = 71, /**< Maximum 2D linear texture height */
    hggcDevAttrMaxTexture2DLinearPitch        = 72, /**< Maximum 2D linear texture pitch in bytes */
    hggcDevAttrMaxTexture2DMipmappedWidth     = 73, /**< Maximum mipmapped 2D texture width */
    hggcDevAttrMaxTexture2DMipmappedHeight    = 74, /**< Maximum mipmapped 2D texture height */
    hggcDevAttrComputeCapabilityMajor         = 75, /**< Major compute capability version number */
    hggcDevAttrComputeCapabilityMinor         = 76, /**< Minor compute capability version number */
    hggcDevAttrMaxTexture1DMipmappedWidth     = 77, /**< Maximum mipmapped 1D texture width */
    hggcDevAttrStreamPrioritiesSupported      = 78, /**< Device supports stream priorities */
    hggcDevAttrGlobalL1CacheSupported         = 79, /**< Device supports caching globals in L1 */
    hggcDevAttrLocalL1CacheSupported          = 80, /**< Device supports caching locals in L1 */
    hggcDevAttrMaxSharedMemoryPerMultiprocessor = 81, /**< Maximum shared memory available per multiprocessor in bytes */
    hggcDevAttrMaxRegistersPerMultiprocessor  = 82, /**< Maximum number of 32-bit registers available per multiprocessor */
    hggcDevAttrManagedMemory                  = 83, /**< Device can allocate managed memory on this system */
    hggcDevAttrIsMultiGpuBoard                = 84, /**< Device is on a multi-GPU board */
    hggcDevAttrMultiGpuBoardGroupID           = 85, /**< Unique identifier for a group of devices on the same multi-GPU board */
    hggcDevAttrHostNativeAtomicSupported      = 86, /**< Link between the device and the host supports native atomic operations */
    hggcDevAttrSingleToDoublePrecisionPerfRatio = 87, /**< Ratio of single precision performance (in floating-point operations per second) to double precision performance */
    hggcDevAttrPageableMemoryAccess           = 88, /**< Device supports coherently accessing pageable memory without calling hggcHostRegister on it */
    hggcDevAttrConcurrentManagedAccess        = 89, /**< Device can coherently access managed memory concurrently with the CPU */
    hggcDevAttrComputePreemptionSupported     = 90, /**< Device supports Compute Preemption */
    hggcDevAttrCanUseHostPointerForRegisteredMem = 91, /**< Device can access host registered memory at the same virtual address as the CPU */
    hggcDevAttrReserved92                     = 92,
    hggcDevAttrReserved93                     = 93,
    hggcDevAttrReserved94                     = 94,
    hggcDevAttrCooperativeLaunch              = 95, /**< Device supports launching cooperative kernels via ::hggcLaunchCooperativeKernel*/
    hggcDevAttrCooperativeMultiDeviceLaunch   = 96, /**< Deprecated, hggcLaunchCooperativeKernelMultiDevice is deprecated. */
    hggcDevAttrMaxSharedMemoryPerBlockOptin   = 97, /**< The maximum optin shared memory per block. This value may vary by chip. See ::hggcFuncSetAttribute */
    hggcDevAttrCanFlushRemoteWrites           = 98, /**< Device supports flushing of outstanding remote writes. */
    hggcDevAttrHostRegisterSupported          = 99, /**< Device supports host memory registration via ::hggcHostRegister. */
    hggcDevAttrPageableMemoryAccessUsesHostPageTables = 100, /**< Device accesses pageable memory via the host's page tables. */
    hggcDevAttrDirectManagedMemAccessFromHost = 101, /**< Host can directly access managed memory on the device without migration. */
    hggcDevAttrMaxBlocksPerMultiprocessor     = 106, /**< Maximum number of blocks per multiprocessor */
    hggcDevAttrMaxPersistingL2CacheSize       = 108, /**< Maximum L2 persisting lines capacity setting in bytes. */
    hggcDevAttrMaxAccessPolicyWindowSize      = 109, /**< Maximum value of hggcAccessPolicyWindow::num_bytes. */
    hggcDevAttrReservedSharedMemoryPerBlock   = 111, /**< Shared memory reserved by HGGC driver per block in bytes */
    hggcDevAttrSparseCudaArraySupported       = 112, /**< Device supports sparse HGGC arrays and sparse HGGC mipmapped arrays */
    hggcDevAttrHostRegisterReadOnlySupported  = 113,  /**< Device supports using the ::hggcHostRegister flag hggcHostRegisterReadOnly to register memory that must be mapped as read-only to the GPU */
    hggcDevAttrTimelineSemaphoreInteropSupported = 114,  /**< External timeline semaphore interop is supported on the device */
    hggcDevAttrMaxTimelineSemaphoreInteropSupported = 114,  /**< Deprecated, External timeline semaphore interop is supported on the device */
    hggcDevAttrMemoryPoolsSupported           = 115, /**< Device supports using the ::hggcMallocAsync and ::hggcMemPool family of APIs */
    hggcDevAttrGPUDirectRDMASupported         = 116, /**< Device supports GPUDirect RDMA APIs, like nvidia_p2p_get_pages (see https://docs.nvidia.com/cuda/gpudirect-rdma for more information) */
    hggcDevAttrGPUDirectRDMAFlushWritesOptions = 117, /**< The returned attribute shall be interpreted as a bitmask, where the individual bits are listed in the ::hggcFlushGPUDirectRDMAWritesOptions enum */
    hggcDevAttrGPUDirectRDMAWritesOrdering    = 118, /**< GPUDirect RDMA writes to the device do not need to be flushed for consumers within the scope indicated by the returned attribute. See ::hggcGPUDirectRDMAWritesOrdering for the numerical values returned here. */
    hggcDevAttrMemoryPoolSupportedHandleTypes = 119, /**< Handle types supported with mempool based IPC */
    hggcDevAttrClusterLaunch                  = 120, /**< Indicates device supports cluster launch */
    hggcDevAttrDeferredMappingCudaArraySupported = 121, /**< Device supports deferred mapping HGGC arrays and HGGC mipmapped arrays */
    hggcDevAttrReserved122                    = 122,
    hggcDevAttrReserved123                    = 123,
    hggcDevAttrReserved124                    = 124,
    hggcDevAttrIpcEventSupport                = 125, /**< Device supports IPC Events. */
    hggcDevAttrMemSyncDomainCount             = 126, /**< Number of memory synchronization domains the device supports. */
    hggcDevAttrReserved127                    = 127,
    hggcDevAttrReserved128                    = 128,
    hggcDevAttrReserved129                    = 129,
    hggcDevAttrNumaConfig                     = 130, /**< NUMA configuration of a device: value is of type hggcDeviceNumaConfig enum */
    hggcDevAttrNumaId                         = 131, /**< NUMA node ID of the GPU memory */
    hggcDevAttrReserved132                    = 132,
    hggcDevAttrMpsEnabled                     = 133, /**< Contexts created on this device will be shared via MPS */
    hggcDevAttrHostNumaId                     = 134, /**< NUMA ID of the host node closest to the device. Returns -1 when system does not support NUMA. */
    hggcDevAttrMax                            = 135,
    hggcDevAttrPrivateStart                   = 200,
    hggcDevAttrMaxPersistentL2CacheSize       = hggcDevAttrPrivateStart,  /**< Device's maximum L2 persisting lines capacity setting in bytes */
    hggcDevAttrPpuId                          = 201, /**< Device's PPU ID */
    hggcDevAttrDispatchMask                   = 202, /**< Device's dispatch mask (CE and CU mask) */
    hggcDevAttrPrivateEnd
};

/**
 * HGGC memory pool attributes
 */
enum __device_builtin__ hggcMemPoolAttr
{
    /**
     * (value type = int)
     * Allow cuMemAllocAsync to use memory asynchronously freed
     * in another streams as long as a stream ordering dependency
     * of the allocating stream on the free action exists.
     * Cuda events and null stream interactions can create the required
     * stream ordered dependencies. (default enabled)
     */
    hggcMemPoolReuseFollowEventDependencies   = 0x1,

    /**
     * (value type = int)
     * Allow reuse of already completed frees when there is no dependency
     * between the free and allocation. (default enabled)
     */
    hggcMemPoolReuseAllowOpportunistic        = 0x2,

    /**
     * (value type = int)
     * Allow cuMemAllocAsync to insert new stream dependencies
     * in order to establish the stream ordering required to reuse
     * a piece of memory released by cuFreeAsync (default enabled).
     */
    hggcMemPoolReuseAllowInternalDependencies = 0x3,


    /**
     * (value type = cuuint64_t)
     * Amount of reserved memory in bytes to hold onto before trying
     * to release memory back to the OS. When more than the release
     * threshold bytes of memory are held by the memory pool, the
     * allocator will try to release memory back to the OS on the
     * next call to stream, event or context synchronize. (default 0)
     */
    hggcMemPoolAttrReleaseThreshold           = 0x4,

    /**
     * (value type = cuuint64_t)
     * Amount of backing memory currently allocated for the mempool.
     */
    hggcMemPoolAttrReservedMemCurrent         = 0x5,

    /**
     * (value type = cuuint64_t)
     * High watermark of backing memory allocated for the mempool since the
     * last time it was reset. High watermark can only be reset to zero.
     */
    hggcMemPoolAttrReservedMemHigh            = 0x6,

    /**
     * (value type = cuuint64_t)
     * Amount of memory from the pool that is currently in use by the application.
     */
    hggcMemPoolAttrUsedMemCurrent             = 0x7,

    /**
     * (value type = cuuint64_t)
     * High watermark of the amount of memory from the pool that was in use by the application since
     * the last time it was reset. High watermark can only be reset to zero.
     */
    hggcMemPoolAttrUsedMemHigh                = 0x8
};

/**
 * Specifies the type of location
 */
enum __device_builtin__ hggcMemLocationType {
    hggcMemLocationTypeInvalid = 0,
    hggcMemLocationTypeDevice = 1  /**< Location is a device location, thus id is a device ordinal */
    , hggcMemLocationTypeHost = 2 /**< Location is host, id is ignored */
    , hggcMemLocationTypeHostNuma = 3 /**< Location is a host NUMA node, thus id is a host NUMA node id */
    , hggcMemLocationTypeHostNumaCurrent = 4 /**< Location is the host NUMA node closest to the current thread's CPU, id is ignored */
};

/**
 * Specifies a memory location.
 *
 * To specify a gpu, set type = ::hggcMemLocationTypeDevice and set id = the gpu's device ordinal.
 * To specify a cpu NUMA node, set type = ::hggcMemLocationTypeHostNuma and set id = host NUMA node id.
 */
struct __device_builtin__ hggcMemLocation {
    enum hggcMemLocationType type;  /**< Specifies the location type, which modifies the meaning of id. */
    int id;                         /**< identifier for a given this location's ::HGmemLocationType. */
};

/**
 * Specifies the memory protection flags for mapping.
 */
enum __device_builtin__ hggcMemAccessFlags {
    hggcMemAccessFlagsProtNone      = 0,  /**< Default, make the address range not accessible */
    hggcMemAccessFlagsProtRead      = 1,  /**< Make the address range read accessible */
    hggcMemAccessFlagsProtReadWrite = 3   /**< Make the address range read-write accessible */
};

/**
 * Memory access descriptor
 */
struct __device_builtin__ hggcMemAccessDesc {
    struct hggcMemLocation  location; /**< Location on which the request is to change it's accessibility */
    enum hggcMemAccessFlags flags;    /**< ::HGmemProt accessibility flags to set on the request */
};

/**
 * Defines the allocation types available
 */
enum __device_builtin__ hggcMemAllocationType {
    hggcMemAllocationTypeInvalid = 0x0,
    /** This allocation type is 'pinned', i.e. cannot migrate from its current
      * location while the application is actively using it
      */
    hggcMemAllocationTypePinned  = 0x1,
    hggcMemAllocationTypeMax     = 0x7FFFFFFF
};

/**
 * Flags for specifying particular handle types
 */
enum __device_builtin__ hggcMemAllocationHandleType {
    hggcMemHandleTypeNone                    = 0x0,  /**< Does not allow any export mechanism. > */
    hggcMemHandleTypePosixFileDescriptor     = 0x1,  /**< Allows a file descriptor to be used for exporting. Permitted only on POSIX systems. (int) */
    hggcMemHandleTypeWin32                   = 0x2,  /**< Allows a Win32 NT handle to be used for exporting. (HANDLE) */
    hggcMemHandleTypeWin32Kmt                = 0x4   /**< Allows a Win32 KMT handle to be used for exporting. (D3DKMT_HANDLE) */
};

/**
 * Specifies the properties of allocations made from the pool.
 */
struct __device_builtin__ hggcMemPoolProps {
    enum hggcMemAllocationType         allocType;   /**< Allocation type. Currently must be specified as hggcMemAllocationTypePinned */
    enum hggcMemAllocationHandleType   handleTypes; /**< Handle types that will be supported by allocations from the pool. */
    struct hggcMemLocation             location;    /**< Location allocations should reside. */
    /**
     * Windows-specific LPSECURITYATTRIBUTES required when
     * ::hggcMemHandleTypeWin32 is specified.  This security attribute defines
     * the scope of which exported allocations may be tranferred to other
     * processes.  In all other cases, this field is required to be zero.
     */
    void                              *win32SecurityAttributes;
    size_t                             maxSize;     /**< Maximum pool size. When set to 0, defaults to a system dependent value.*/
    unsigned char                      reserved[56]; /**< reserved for future use, must be 0 */
};

/**
 * Opaque data for exporting a pool allocation
 */
struct __device_builtin__ hggcMemPoolPtrExportData {
    unsigned char reserved[64];
};

/**
 * Memory allocation node parameters
 */
struct __device_builtin__ hggcMemAllocNodeParams {
    /**
    * in: location where the allocation should reside (specified in ::location).
    * ::handleTypes must be ::hggcMemHandleTypeNone. IPC is not supported.
    */
    struct hggcMemPoolProps         poolProps;       /**< in: array of memory access descriptors. Used to describe peer GPU access */
    const struct hggcMemAccessDesc *accessDescs;     /**< in: number of memory access descriptors.  Must not exceed the number of GPUs. */
    size_t                          accessDescCount; /**< in: Number of `accessDescs`s */
    size_t                          bytesize;        /**< in: size in bytes of the requested allocation */
    void                           *dptr;            /**< out: address of the allocation returned by HGGC */
};

/**
 * Memory allocation node parameters
 */
struct __device_builtin__ hggcMemAllocNodeParamsV2 {
    /**
    * in: location where the allocation should reside (specified in ::location).
    * ::handleTypes must be ::hggcMemHandleTypeNone. IPC is not supported.
    */
    struct hggcMemPoolProps         poolProps;       /**< in: array of memory access descriptors. Used to describe peer GPU access */
    const struct hggcMemAccessDesc *accessDescs;     /**< in: number of memory access descriptors.  Must not exceed the number of GPUs. */
    size_t                          accessDescCount; /**< in: Number of `accessDescs`s */
    size_t                          bytesize;        /**< in: size in bytes of the requested allocation */
    void                           *dptr;            /**< out: address of the allocation returned by HGGC */
};

/**
 * Memory free node parameters
 */
struct __device_builtin__ hggcMemFreeNodeParams {
    void *dptr; /**< in: the pointer to free */
};

/**
 * Graph memory attributes
 */
enum __device_builtin__ hggcGraphMemAttributeType {
    /**
     * (value type = cuuint64_t)
     * Amount of memory, in bytes, currently associated with graphs.
     */
    hggcGraphMemAttrUsedMemCurrent      = 0x0,

    /**
     * (value type = cuuint64_t)
     * High watermark of memory, in bytes, associated with graphs since the
     * last time it was reset.  High watermark can only be reset to zero.
     */
    hggcGraphMemAttrUsedMemHigh         = 0x1,

    /**
     * (value type = cuuint64_t)
     * Amount of memory, in bytes, currently allocated for use by
     * the HGGC graphs asynchronous allocator.
     */
    hggcGraphMemAttrReservedMemCurrent  = 0x2,

    /**
     * (value type = cuuint64_t)
     * High watermark of memory, in bytes, currently allocated for use by
     * the HGGC graphs asynchronous allocator.
     */
    hggcGraphMemAttrReservedMemHigh     = 0x3
};

/**
 * HGGC device P2P attributes
 */

enum __device_builtin__ hggcDeviceP2PAttr {
    hggcDevP2PAttrPerformanceRank              = 1, /**< A relative value indicating the performance of the link between two devices */
    hggcDevP2PAttrAccessSupported              = 2, /**< Peer access is enabled */
    hggcDevP2PAttrNativeAtomicSupported        = 3, /**< Native atomic operation over the link supported */
    hggcDevP2PAttrCudaArrayAccessSupported     = 4, /**< Accessing HGGC arrays over the link supported */
    hggcDevP2PAttrMinPath                      = 256, /**< Path count between two devices */
    hggcDevP2PAttrBandWidth                    = 257, /**< Band width in MB */
    hggcDevP2PAttrIsNeighbor                   = 258, /**< Whether two devices are direct neighbor or not */
};

/**
 * HGGC UUID types
 */
#ifndef HG_UUID_HAS_BEEN_DEFINED
#define HG_UUID_HAS_BEEN_DEFINED
struct __device_builtin__ HGuuid_st {     /**< HGGC definition of UUID */
    char bytes[16];
};
typedef __device_builtin__ struct HGuuid_st HGuuid;
#endif
typedef __device_builtin__ struct HGuuid_st hggcUUID_t;

/**
 * HGGC device properties
 */
struct __device_builtin__ hggcDeviceProp
{
    char         name[256];                  /**< ASCII string identifying device */
    hggcUUID_t   uuid;                       /**< 16-byte unique identifier */
    char         luid[8];                    /**< 8-byte locally unique identifier. Value is undefined on TCC and non-Windows platforms */
    unsigned int luidDeviceNodeMask;         /**< LUID device node mask. Value is undefined on TCC and non-Windows platforms */
    size_t       totalGlobalMem;             /**< Global memory available on device in bytes */
    size_t       sharedMemPerBlock;          /**< Shared memory available per block in bytes */
    int          regsPerBlock;               /**< 32-bit registers available per block */
    int          warpSize;                   /**< Warp size in threads */
    size_t       memPitch;                   /**< Maximum pitch in bytes allowed by memory copies */
    int          maxThreadsPerBlock;         /**< Maximum number of threads per block */
    int          maxThreadsDim[3];           /**< Maximum size of each dimension of a block */
    int          maxGridSize[3];             /**< Maximum size of each dimension of a grid */
    int          clockRate;                  /**< Deprecated, Clock frequency in kilohertz */
    size_t       totalConstMem;              /**< Constant memory available on device in bytes */
    int          major;                      /**< Major compute capability */
    int          minor;                      /**< Minor compute capability */
    size_t       textureAlignment;           /**< Alignment requirement for textures */
    size_t       texturePitchAlignment;      /**< Pitch alignment requirement for texture references bound to pitched memory */
    int          deviceOverlap;              /**< Device can concurrently copy memory and execute a kernel. Deprecated. Use instead asyncEngineCount. */
    int          multiProcessorCount;        /**< Number of multiprocessors on device */
    int          kernelExecTimeoutEnabled;   /**< Deprecated, Specified whether there is a run time limit on kernels */
    int          integrated;                 /**< Device is integrated as opposed to discrete */
    int          canMapHostMemory;           /**< Device can map host memory with hggcHostAlloc/hggcHostGetDevicePointer */
    int          computeMode;                /**< Deprecated, Compute mode (See ::hggcComputeMode) */
    int          maxTexture1D;               /**< Maximum 1D texture size */
    int          maxTexture1DMipmap;         /**< Maximum 1D mipmapped texture size */
    int          maxTexture1DLinear;         /**< Deprecated, do not use. Use hggcDeviceGetTexture1DLinearMaxWidth() or cuDeviceGetTexture1DLinearMaxWidth() instead. */
    int          maxTexture2D[2];            /**< Maximum 2D texture dimensions */
    int          maxTexture2DMipmap[2];      /**< Maximum 2D mipmapped texture dimensions */
    int          maxTexture2DLinear[3];      /**< Maximum dimensions (width, height, pitch) for 2D textures bound to pitched memory */
    int          maxTexture2DGather[2];      /**< Maximum 2D texture dimensions if texture gather operations have to be performed */
    int          maxTexture3D[3];            /**< Maximum 3D texture dimensions */
    int          maxTexture3DAlt[3];         /**< Maximum alternate 3D texture dimensions */
    int          maxTextureCubemap;          /**< Maximum Cubemap texture dimensions */
    int          maxTexture1DLayered[2];     /**< Maximum 1D layered texture dimensions */
    int          maxTexture2DLayered[3];     /**< Maximum 2D layered texture dimensions */
    int          maxTextureCubemapLayered[2];/**< Maximum Cubemap layered texture dimensions */
    int          maxSurface1D;               /**< Maximum 1D surface size */
    int          maxSurface2D[2];            /**< Maximum 2D surface dimensions */
    int          maxSurface3D[3];            /**< Maximum 3D surface dimensions */
    int          maxSurface1DLayered[2];     /**< Maximum 1D layered surface dimensions */
    int          maxSurface2DLayered[3];     /**< Maximum 2D layered surface dimensions */
    int          maxSurfaceCubemap;          /**< Maximum Cubemap surface dimensions */
    int          maxSurfaceCubemapLayered[2];/**< Maximum Cubemap layered surface dimensions */
    size_t       surfaceAlignment;           /**< Alignment requirements for surfaces */
    int          concurrentKernels;          /**< Device can possibly execute multiple kernels concurrently */
    int          ECCEnabled;                 /**< Device has ECC support enabled */
    int          pciBusID;                   /**< PCI bus ID of the device */
    int          pciDeviceID;                /**< PCI device ID of the device */
    int          pciDomainID;                /**< PCI domain ID of the device */
    int          tccDriver;                  /**< 1 if device is a Tesla device using TCC driver, 0 otherwise */
    int          asyncEngineCount;           /**< Number of asynchronous engines */
    int          unifiedAddressing;          /**< Device shares a unified address space with the host */
    int          memoryClockRate;            /**< Deprecated, Peak memory clock frequency in kilohertz */
    int          memoryBusWidth;             /**< Global memory bus width in bits */
    int          l2CacheSize;                /**< Size of L2 cache in bytes */
    int          persistingL2CacheMaxSize;   /**< Device's maximum l2 persisting lines capacity setting in bytes */
    int          maxThreadsPerMultiProcessor;/**< Maximum resident threads per multiprocessor */
    int          streamPrioritiesSupported;  /**< Device supports stream priorities */
    int          globalL1CacheSupported;     /**< Device supports caching globals in L1 */
    int          localL1CacheSupported;      /**< Device supports caching locals in L1 */
    size_t       sharedMemPerMultiprocessor; /**< Shared memory available per multiprocessor in bytes */
    int          regsPerMultiprocessor;      /**< 32-bit registers available per multiprocessor */
    int          managedMemory;              /**< Device supports allocating managed memory on this system */
    int          isMultiGpuBoard;            /**< Device is on a multi-GPU board */
    int          multiGpuBoardGroupID;       /**< Unique identifier for a group of devices on the same multi-GPU board */
    int          hostNativeAtomicSupported;  /**< Link between the device and the host supports native atomic operations */
    int          singleToDoublePrecisionPerfRatio; /**< Deprecated, Ratio of single precision performance (in floating-point operations per second) to double precision performance */
    int          pageableMemoryAccess;       /**< Device supports coherently accessing pageable memory without calling hggcHostRegister on it */
    int          concurrentManagedAccess;    /**< Device can coherently access managed memory concurrently with the CPU */
    int          computePreemptionSupported; /**< Device supports Compute Preemption */
    int          canUseHostPointerForRegisteredMem; /**< Device can access host registered memory at the same virtual address as the CPU */
    int          cooperativeLaunch;          /**< Device supports launching cooperative kernels via ::hggcLaunchCooperativeKernel */
    int          cooperativeMultiDeviceLaunch; /**< Deprecated, hggcLaunchCooperativeKernelMultiDevice is deprecated. */
    size_t       sharedMemPerBlockOptin;     /**< Per device maximum shared memory per block usable by special opt in */
    int          pageableMemoryAccessUsesHostPageTables; /**< Device accesses pageable memory via the host's page tables */
    int          directManagedMemAccessFromHost; /**< Host can directly access managed memory on the device without migration. */
    int          maxBlocksPerMultiProcessor; /**< Maximum number of resident blocks per multiprocessor */
    int          accessPolicyMaxWindowSize;  /**< The maximum value of ::hggcAccessPolicyWindow::num_bytes. */
    size_t       reservedSharedMemPerBlock;  /**< Shared memory reserved by HGGC driver per block in bytes */
    int          hostRegisterSupported;      /**< Device supports host memory registration via ::hggcHostRegister. */
    int          sparseCudaArraySupported;   /**< 1 if the device supports sparse HGGC arrays and sparse HGGC mipmapped arrays, 0 otherwise */
    int          hostRegisterReadOnlySupported; /**< Device supports using the ::hggcHostRegister flag hggcHostRegisterReadOnly to register memory that must be mapped as read-only to the GPU */
    int          timelineSemaphoreInteropSupported; /**< External timeline semaphore interop is supported on the device */
    int          memoryPoolsSupported;       /**< 1 if the device supports using the hggcMallocAsync and hggcMemPool family of APIs, 0 otherwise */
    int          gpuDirectRDMASupported;     /**< 1 if the device supports GPUDirect RDMA APIs, 0 otherwise */
    unsigned int gpuDirectRDMAFlushWritesOptions; /**< Bitmask to be interpreted according to the ::hggcFlushGPUDirectRDMAWritesOptions enum */
    int          gpuDirectRDMAWritesOrdering;/**< See the ::hggcGPUDirectRDMAWritesOrdering enum for numerical values */
    unsigned int memoryPoolSupportedHandleTypes; /**< Bitmask of handle types supported with mempool-based IPC */
    int          deferredMappingCudaArraySupported; /**< 1 if the device supports deferred mapping HGGC arrays and HGGC mipmapped arrays */
    int          ipcEventSupported;          /**< Device supports IPC Events. */
    int          clusterLaunch;              /**< Indicates device supports cluster launch */
    int          unifiedFunctionPointers;    /**< Indicates device supports unified pointers */
    int          reserved2[2];
    int          reserved1[1];               /**< Reserved for future use */
    int          reserved[60];               /**< Reserved for future use */
};

/**
 * HGGC IPC Handle Size
 */
#define HGGC_IPC_HANDLE_SIZE 64

/**
 * HGGC IPC event handle
 */
typedef __device_builtin__ struct __device_builtin__ hggcIpcEventHandle_st
{
    char reserved[HGGC_IPC_HANDLE_SIZE];
}hggcIpcEventHandle_t;

/**
 * HGGC IPC memory handle
 */
typedef __device_builtin__ struct __device_builtin__ hggcIpcMemHandle_st
{
    char reserved[HGGC_IPC_HANDLE_SIZE];
}hggcIpcMemHandle_t;

/*
 * HGGC Mem Fabric Handle
 */
typedef __device_builtin__ struct __device_builtin__ hggcMemFabricHandle_st
{
    char reserved[HGGC_IPC_HANDLE_SIZE];
}hggcMemFabricHandle_t;

/**
 * External memory handle types
 */
enum __device_builtin__ hggcExternalMemoryHandleType {
    /**
     * Handle is an opaque file descriptor
     */
    hggcExternalMemoryHandleTypeOpaqueFd         = 1,
    /**
     * Handle is an opaque shared NT handle
     */
    hggcExternalMemoryHandleTypeOpaqueWin32      = 2,
    /**
     * Handle is an opaque, globally shared handle
     */
    hggcExternalMemoryHandleTypeOpaqueWin32Kmt   = 3,
    /**
     * Handle is a D3D12 heap object
     */
    hggcExternalMemoryHandleTypeD3D12Heap        = 4,
    /**
     * Handle is a D3D12 committed resource
     */
    hggcExternalMemoryHandleTypeD3D12Resource    = 5,
    /**
    *  Handle is a shared NT handle to a D3D11 resource
    */
    hggcExternalMemoryHandleTypeD3D11Resource    = 6,
    /**
    *  Handle is a globally shared handle to a D3D11 resource
    */
    hggcExternalMemoryHandleTypeD3D11ResourceKmt = 7,
    /**
    *  Handle is an NvSciBuf object
    */
    hggcExternalMemoryHandleTypeNvSciBuf         = 8
};

/**
 * Indicates that the external memory object is a dedicated resource
 */
#define hggcExternalMemoryDedicated   0x1

/** When the /p flags parameter of ::hggcExternalSemaphoreSignalParams
 * contains this flag, it indicates that signaling an external semaphore object
 * should skip performing appropriate memory synchronization operations over all
 * the external memory objects that are imported as ::hggcExternalMemoryHandleTypeNvSciBuf,
 * which otherwise are performed by default to ensure data coherency with other
 * importers of the same NvSciBuf memory objects.
 */
#define hggcExternalSemaphoreSignalSkipNvSciBufMemSync     0x01

/** When the /p flags parameter of ::hggcExternalSemaphoreWaitParams
 * contains this flag, it indicates that waiting an external semaphore object
 * should skip performing appropriate memory synchronization operations over all
 * the external memory objects that are imported as ::hggcExternalMemoryHandleTypeNvSciBuf,
 * which otherwise are performed by default to ensure data coherency with other
 * importers of the same NvSciBuf memory objects.
 */
#define hggcExternalSemaphoreWaitSkipNvSciBufMemSync       0x02

/**
 * When /p flags of ::hggcDeviceGetNvSciSyncAttributes is set to this,
 * it indicates that application need signaler specific NvSciSyncAttr
 * to be filled by ::hggcDeviceGetNvSciSyncAttributes.
 */
#define hggcNvSciSyncAttrSignal       0x1

/**
 * When /p flags of ::hggcDeviceGetNvSciSyncAttributes is set to this,
 * it indicates that application need waiter specific NvSciSyncAttr
 * to be filled by ::hggcDeviceGetNvSciSyncAttributes.
 */
#define hggcNvSciSyncAttrWait         0x2

/**
 * External memory handle descriptor
 */
struct __device_builtin__ hggcExternalMemoryHandleDesc {
    /**
     * Type of the handle
     */
    enum  hggcExternalMemoryHandleType type;
    union {
        /**
         * File descriptor referencing the memory object. Valid
         * when type is
         * ::hggcExternalMemoryHandleTypeOpaqueFd
         */
        int fd;
        /**
         * Win32 handle referencing the semaphore object. Valid when
         * type is one of the following:
         * - ::hggcExternalMemoryHandleTypeOpaqueWin32
         * - ::hggcExternalMemoryHandleTypeOpaqueWin32Kmt
         * - ::hggcExternalMemoryHandleTypeD3D12Heap
         * - ::hggcExternalMemoryHandleTypeD3D12Resource
		 * - ::hggcExternalMemoryHandleTypeD3D11Resource
		 * - ::hggcExternalMemoryHandleTypeD3D11ResourceKmt
         * Exactly one of 'handle' and 'name' must be non-NULL. If
         * type is one of the following:
         * ::hggcExternalMemoryHandleTypeOpaqueWin32Kmt
         * ::hggcExternalMemoryHandleTypeD3D11ResourceKmt
         * then 'name' must be NULL.
         */
        struct {
            /**
             * Valid NT handle. Must be NULL if 'name' is non-NULL
             */
            void *handle;
            /**
             * Name of a valid memory object.
             * Must be NULL if 'handle' is non-NULL.
             */
            const void *name;
        } win32;
        /**
         * A handle representing NvSciBuf Object. Valid when type
         * is ::hggcExternalMemoryHandleTypeNvSciBuf
         */
        const void *nvSciBufObject;
    } handle;
    /**
     * Size of the memory allocation
     */
    unsigned long long size;
    /**
     * Flags must either be zero or ::hggcExternalMemoryDedicated
     */
    unsigned int flags;
};

/**
 * External memory buffer descriptor
 */
struct __device_builtin__ hggcExternalMemoryBufferDesc {
    /**
     * Offset into the memory object where the buffer's base is
     */
    unsigned long long offset;
    /**
     * Size of the buffer
     */
    unsigned long long size;
    /**
     * Flags reserved for future use. Must be zero.
     */
    unsigned int flags;
};

/**
 * External memory mipmap descriptor
 */
struct __device_builtin__ hggcExternalMemoryMipmappedArrayDesc {
    /**
     * Offset into the memory object where the base level of the
     * mipmap chain is.
     */
    unsigned long long offset;
    /**
     * Format of base level of the mipmap chain
     */
    struct hggcChannelFormatDesc formatDesc;
    /**
     * Dimensions of base level of the mipmap chain
     */
    struct hggcExtent extent;
    /**
     * Flags associated with HGGC mipmapped arrays.
     * See ::hggcMallocMipmappedArray
     */
    unsigned int flags;
    /**
     * Total number of levels in the mipmap chain
     */
    unsigned int numLevels;
};

/**
 * External semaphore handle types
 */
enum __device_builtin__ hggcExternalSemaphoreHandleType {
    /**
     * Handle is an opaque file descriptor
     */
    hggcExternalSemaphoreHandleTypeOpaqueFd       = 1,
    /**
     * Handle is an opaque shared NT handle
     */
    hggcExternalSemaphoreHandleTypeOpaqueWin32    = 2,
    /**
     * Handle is an opaque, globally shared handle
     */
    hggcExternalSemaphoreHandleTypeOpaqueWin32Kmt = 3,
    /**
     * Handle is a shared NT handle referencing a D3D12 fence object
     */
    hggcExternalSemaphoreHandleTypeD3D12Fence     = 4,
    /**
     * Handle is a shared NT handle referencing a D3D11 fence object
     */
    hggcExternalSemaphoreHandleTypeD3D11Fence     = 5,
    /**
     * Opaque handle to NvSciSync Object
     */
     hggcExternalSemaphoreHandleTypeNvSciSync     = 6,
    /**
     * Handle is a shared NT handle referencing a D3D11 keyed mutex object
     */
    hggcExternalSemaphoreHandleTypeKeyedMutex     = 7,
    /**
     * Handle is a shared KMT handle referencing a D3D11 keyed mutex object
     */
    hggcExternalSemaphoreHandleTypeKeyedMutexKmt  = 8,
    /**
     * Handle is an opaque handle file descriptor referencing a timeline semaphore
     */
    hggcExternalSemaphoreHandleTypeTimelineSemaphoreFd  = 9,
    /**
     * Handle is an opaque handle file descriptor referencing a timeline semaphore
     */
    hggcExternalSemaphoreHandleTypeTimelineSemaphoreWin32  = 10
};

/**
 * External semaphore handle descriptor
 */
struct __device_builtin__ hggcExternalSemaphoreHandleDesc {
    /**
     * Type of the handle
     */
    enum hggcExternalSemaphoreHandleType type;
    union {
        /**
         * File descriptor referencing the semaphore object. Valid when
         * type is one of the following:
         * - ::hggcExternalSemaphoreHandleTypeOpaqueFd
         * - ::hggcExternalSemaphoreHandleTypeTimelineSemaphoreFd
         */
        int fd;
        /**
         * Win32 handle referencing the semaphore object. Valid when
         * type is one of the following:
         * - ::hggcExternalSemaphoreHandleTypeOpaqueWin32
         * - ::hggcExternalSemaphoreHandleTypeOpaqueWin32Kmt
         * - ::hggcExternalSemaphoreHandleTypeD3D12Fence
         * - ::hggcExternalSemaphoreHandleTypeD3D11Fence
         * - ::hggcExternalSemaphoreHandleTypeKeyedMutex
         * - ::hggcExternalSemaphoreHandleTypeTimelineSemaphoreWin32
         * Exactly one of 'handle' and 'name' must be non-NULL. If
         * type is one of the following:
         * ::hggcExternalSemaphoreHandleTypeOpaqueWin32Kmt
         * ::hggcExternalSemaphoreHandleTypeKeyedMutexKmt
         * then 'name' must be NULL.
         */
        struct {
            /**
             * Valid NT handle. Must be NULL if 'name' is non-NULL
             */
            void *handle;
            /**
             * Name of a valid synchronization primitive.
             * Must be NULL if 'handle' is non-NULL.
             */
            const void *name;
        } win32;
        /**
         * Valid NvSciSyncObj. Must be non NULL
         */
        const void* nvSciSyncObj;
    } handle;
    /**
     * Flags reserved for the future. Must be zero.
     */
    unsigned int flags;
};

/**
 * External semaphore signal parameters(deprecated)
 */
struct __device_builtin__ hggcExternalSemaphoreSignalParams_v1 {
    struct {
        /**
         * Parameters for fence objects
         */
        struct {
            /**
             * Value of fence to be signaled
             */
            unsigned long long value;
        } fence;
        union {
            /**
             * Pointer to NvSciSyncFence. Valid if ::hggcExternalSemaphoreHandleType
             * is of type ::hggcExternalSemaphoreHandleTypeNvSciSync.
             */
            void *fence;
            unsigned long long reserved;
        } nvSciSync;
        /**
         * Parameters for keyed mutex objects
         */
        struct {
            /*
             * Value of key to release the mutex with
             */
            unsigned long long key;
        } keyedMutex;
    } params;
    /**
     * Only when ::hggcExternalSemaphoreSignalParams is used to
     * signal a ::hggcExternalSemaphore_t of type
     * ::hggcExternalSemaphoreHandleTypeNvSciSync, the valid flag is
     * ::hggcExternalSemaphoreSignalSkipNvSciBufMemSync: which indicates
     * that while signaling the ::hggcExternalSemaphore_t, no memory
     * synchronization operations should be performed for any external memory
     * object imported as ::hggcExternalMemoryHandleTypeNvSciBuf.
     * For all other types of ::hggcExternalSemaphore_t, flags must be zero.
     */
    unsigned int flags;
};

/**
* External semaphore wait parameters(deprecated)
*/
struct __device_builtin__ hggcExternalSemaphoreWaitParams_v1 {
    struct {
        /**
        * Parameters for fence objects
        */
        struct {
            /**
            * Value of fence to be waited on
            */
            unsigned long long value;
        } fence;
        union {
            /**
             * Pointer to NvSciSyncFence. Valid if ::hggcExternalSemaphoreHandleType
             * is of type ::hggcExternalSemaphoreHandleTypeNvSciSync.
             */
            void *fence;
            unsigned long long reserved;
        } nvSciSync;
        /**
         * Parameters for keyed mutex objects
         */
        struct {
            /**
             * Value of key to acquire the mutex with
             */
            unsigned long long key;
            /**
             * Timeout in milliseconds to wait to acquire the mutex
             */
            unsigned int timeoutMs;
        } keyedMutex;
    } params;
    /**
     * Only when ::hggcExternalSemaphoreSignalParams is used to
     * signal a ::hggcExternalSemaphore_t of type
     * ::hggcExternalSemaphoreHandleTypeNvSciSync, the valid flag is
     * ::hggcExternalSemaphoreSignalSkipNvSciBufMemSync: which indicates
     * that while waiting for the ::hggcExternalSemaphore_t, no memory
     * synchronization operations should be performed for any external memory
     * object imported as ::hggcExternalMemoryHandleTypeNvSciBuf.
     * For all other types of ::hggcExternalSemaphore_t, flags must be zero.
     */
    unsigned int flags;
};

/**
 * External semaphore signal parameters, compatible with driver type
 */
struct __device_builtin__ hggcExternalSemaphoreSignalParams{
    struct {
        /**
         * Parameters for fence objects
         */
        struct {
            /**
             * Value of fence to be signaled
             */
            unsigned long long value;
        } fence;
        union {
            /**
             * Pointer to NvSciSyncFence. Valid if ::hggcExternalSemaphoreHandleType
             * is of type ::hggcExternalSemaphoreHandleTypeNvSciSync.
             */
            void *fence;
            unsigned long long reserved;
        } nvSciSync;
        /**
         * Parameters for keyed mutex objects
         */
        struct {
            /*
             * Value of key to release the mutex with
             */
            unsigned long long key;
        } keyedMutex;
        unsigned int reserved[12];
    } params;
    /**
     * Only when ::hggcExternalSemaphoreSignalParams is used to
     * signal a ::hggcExternalSemaphore_t of type
     * ::hggcExternalSemaphoreHandleTypeNvSciSync, the valid flag is
     * ::hggcExternalSemaphoreSignalSkipNvSciBufMemSync: which indicates
     * that while signaling the ::hggcExternalSemaphore_t, no memory
     * synchronization operations should be performed for any external memory
     * object imported as ::hggcExternalMemoryHandleTypeNvSciBuf.
     * For all other types of ::hggcExternalSemaphore_t, flags must be zero.
     */
    unsigned int flags;
    unsigned int reserved[16];
};

/**
 * External semaphore wait parameters, compatible with driver type
 */
struct __device_builtin__ hggcExternalSemaphoreWaitParams {
    struct {
        /**
        * Parameters for fence objects
        */
        struct {
            /**
            * Value of fence to be waited on
            */
            unsigned long long value;
        } fence;
        union {
            /**
             * Pointer to NvSciSyncFence. Valid if ::hggcExternalSemaphoreHandleType
             * is of type ::hggcExternalSemaphoreHandleTypeNvSciSync.
             */
            void *fence;
            unsigned long long reserved;
        } nvSciSync;
        /**
         * Parameters for keyed mutex objects
         */
        struct {
            /**
             * Value of key to acquire the mutex with
             */
            unsigned long long key;
            /**
             * Timeout in milliseconds to wait to acquire the mutex
             */
            unsigned int timeoutMs;
        } keyedMutex;
        unsigned int reserved[10];
    } params;
    /**
     * Only when ::hggcExternalSemaphoreSignalParams is used to
     * signal a ::hggcExternalSemaphore_t of type
     * ::hggcExternalSemaphoreHandleTypeNvSciSync, the valid flag is
     * ::hggcExternalSemaphoreSignalSkipNvSciBufMemSync: which indicates
     * that while waiting for the ::hggcExternalSemaphore_t, no memory
     * synchronization operations should be performed for any external memory
     * object imported as ::hggcExternalMemoryHandleTypeNvSciBuf.
     * For all other types of ::hggcExternalSemaphore_t, flags must be zero.
     */
    unsigned int flags;
    unsigned int reserved[16];
};

/*******************************************************************************
*                                                                              *
*  SHORTHAND TYPE DEFINITION USED BY RUNTIME API                               *
*                                                                              *
*******************************************************************************/

/**
 * HGGC Error types
 */
typedef __device_builtin__ enum hggcError hggcError_t;

/**
 * HGGC stream
 */
typedef __device_builtin__ struct HGstream_st *hggcStream_t;

/**
 * HGGC event types
 */
typedef __device_builtin__ struct HGevent_st *hggcEvent_t;

/**
 * HGGC output file modes
 */
typedef __device_builtin__ enum hggcOutputMode hggcOutputMode_t;

/**
 * HGGC graphics resource types
 */
typedef __device_builtin__ struct hggcGraphicsResource *hggcGraphicsResource_t;

/**
 * HGGC external memory
 */
typedef __device_builtin__ struct HGexternalMemory_st *hggcExternalMemory_t;

/**
 * HGGC external semaphore
 */
typedef __device_builtin__ struct HGexternalSemaphore_st *hggcExternalSemaphore_t;

/**
 * HGGC graph
 */
typedef __device_builtin__ struct HGgraph_st *hggcGraph_t;

/**
 * HGGC graph node.
 */
typedef __device_builtin__ struct HGgraphNode_st *hggcGraphNode_t;

/**
 * HGGC user object for graphs
 */
typedef __device_builtin__ struct HGuserObject_st *hggcUserObject_t;

/**
 * HGGC handle for conditional graph nodes
 */
typedef __device_builtin__ unsigned long long hggcGraphConditionalHandle;

/**
 * HGGC function
 */
typedef __device_builtin__ struct HGfunc_st *hggcFunction_t;

/**
 * HGGC kernel
 */
typedef __device_builtin__ struct HGkern_st *hggcKernel_t;

/**
 * HGGC memory pool
 */
typedef __device_builtin__ struct HGmemPoolHandle_st *hggcMemPool_t;

/**
 * HGGC cooperative group scope
 */
enum __device_builtin__ hggcCGScope {
    hggcCGScopeInvalid   = 0, /**< Invalid cooperative group scope */
    hggcCGScopeGrid      = 1, /**< Scope represented by a grid_group */
    hggcCGScopeMultiGrid = 2  /**< Scope represented by a multi_grid_group */
};

/**
 * HGGC launch parameters
 */
struct __device_builtin__ hggcLaunchParams
{
    void *func;          /**< Device function symbol */
    dim3 gridDim;        /**< Grid dimentions */
    dim3 blockDim;       /**< Block dimentions */
    void **args;         /**< Arguments */
    size_t sharedMem;    /**< Shared memory */
    hggcStream_t stream; /**< Stream identifier */
};

/**
 * HGGC GPU kernel node parameters
 */
struct __device_builtin__ hggcKernelNodeParams {
    void* func;                     /**< Kernel to launch */
    dim3 gridDim;                   /**< Grid dimensions */
    dim3 blockDim;                  /**< Block dimensions */
    unsigned int sharedMemBytes;    /**< Dynamic shared-memory size per thread block in bytes */
    void **kernelParams;            /**< Array of pointers to individual kernel arguments*/
    void **extra;                   /**< Pointer to kernel arguments in the "extra" format */
};

/**
 * HGGC GPU kernel node parameters
 */
struct __device_builtin__ hggcKernelNodeParamsV2 {
    void* func;                     /**< Kernel to launch */
    #if !defined(__cplusplus) || __cplusplus >= 201103L
        dim3 gridDim;                   /**< Grid dimensions */
        dim3 blockDim;                  /**< Block dimensions */
    #else
        /* Union members cannot have nontrivial constructors until C++11. */
        uint3 gridDim;                  /**< Grid dimensions */
        uint3 blockDim;                 /**< Block dimensions */
    #endif
    unsigned int sharedMemBytes;    /**< Dynamic shared-memory size per thread block in bytes */
    void **kernelParams;            /**< Array of pointers to individual kernel arguments*/
    void **extra;                   /**< Pointer to kernel arguments in the "extra" format */
};

/**
 * External semaphore signal node parameters
 */
struct __device_builtin__ hggcExternalSemaphoreSignalNodeParams {
    hggcExternalSemaphore_t* extSemArray;                        /**< Array of external semaphore handles. */
    const struct hggcExternalSemaphoreSignalParams* paramsArray; /**< Array of external semaphore signal parameters. */
    unsigned int numExtSems;                                     /**< Number of handles and parameters supplied in extSemArray and paramsArray. */
};

/**
 * External semaphore signal node parameters
 */
struct __device_builtin__ hggcExternalSemaphoreSignalNodeParamsV2 {
    hggcExternalSemaphore_t* extSemArray;                        /**< Array of external semaphore handles. */
    const struct hggcExternalSemaphoreSignalParams* paramsArray; /**< Array of external semaphore signal parameters. */
    unsigned int numExtSems;                                     /**< Number of handles and parameters supplied in extSemArray and paramsArray. */
};

/**
 * External semaphore wait node parameters
 */
struct __device_builtin__ hggcExternalSemaphoreWaitNodeParams {
    hggcExternalSemaphore_t* extSemArray;                      /**< Array of external semaphore handles. */
    const struct hggcExternalSemaphoreWaitParams* paramsArray; /**< Array of external semaphore wait parameters. */
    unsigned int numExtSems;                                   /**< Number of handles and parameters supplied in extSemArray and paramsArray. */
};

/**
 * External semaphore wait node parameters
 */
struct __device_builtin__ hggcExternalSemaphoreWaitNodeParamsV2 {
    hggcExternalSemaphore_t* extSemArray;                      /**< Array of external semaphore handles. */
    const struct hggcExternalSemaphoreWaitParams* paramsArray; /**< Array of external semaphore wait parameters. */
    unsigned int numExtSems;                                   /**< Number of handles and parameters supplied in extSemArray and paramsArray. */
};

enum __device_builtin__ hggcGraphConditionalHandleFlags {
    hggcGraphCondAssignDefault = 1 /**< Apply default handle value when graph is launched. */
};

/**
 * HGGC conditional node types
 */
enum __device_builtin__ hggcGraphConditionalNodeType {
     hggcGraphCondTypeIf = 0,      /**< Conditional 'if' Node. Body executed once if condition value is non-zero. */
     hggcGraphCondTypeWhile = 1,   /**< Conditional 'while' Node. Body executed repeatedly while condition value is non-zero. */
};

/**
 * HGGC conditional node parameters
 */
struct __device_builtin__ hggcConditionalNodeParams {
    hggcGraphConditionalHandle handle;       /**< Conditional node handle.
                                                  Handles must be created in advance of creating the node
                                                  using ::hggcGraphConditionalHandleCreate. */
    enum hggcGraphConditionalNodeType type;  /**< Type of conditional node. */
    unsigned int size;                       /**< Size of graph output array.  Must be 1 for WHILE nodes, 1 or 2 for IF nodes, and >0 for SWITCH nodes. */
    hggcGraph_t *phGraph_out;                /**< HGGC-owned array populated with conditional node child graphs during creation of the node.
                                                  Valid for the lifetime of the conditional node.
                                                  The contents of the graph(s) are subject to the following constraints:

                                                  - Allowed node types are kernel nodes, empty nodes, child graphs, memsets,
                                                    memcopies, and conditionals. This applies recursively to child graphs and conditional bodies.
                                                  - All kernels, including kernels in nested conditionals or child graphs at any level,
                                                    must belong to the same HGGC context.

                                                  These graphs may be populated using graph node creation APIs or ::hggcStreamBeginCaptureToGraph. */
};

/**
* HGGC Graph node types
*/
enum __device_builtin__ hggcGraphNodeType {
    hggcGraphNodeTypeKernel      = 0x00, /**< GPU kernel node */
    hggcGraphNodeTypeMemcpy      = 0x01, /**< Memcpy node */
    hggcGraphNodeTypeMemset      = 0x02, /**< Memset node */
    hggcGraphNodeTypeHost        = 0x03, /**< Host (executable) node */
    hggcGraphNodeTypeGraph       = 0x04, /**< Node which executes an embedded graph */
    hggcGraphNodeTypeEmpty       = 0x05, /**< Empty (no-op) node */
    hggcGraphNodeTypeWaitEvent   = 0x06, /**< External event wait node */
    hggcGraphNodeTypeEventRecord = 0x07, /**< External event record node */
    hggcGraphNodeTypeExtSemaphoreSignal = 0x08, /**< External semaphore signal node */
    hggcGraphNodeTypeExtSemaphoreWait = 0x09, /**< External semaphore wait node */
    hggcGraphNodeTypeMemAlloc    = 0x0a, /**< Memory allocation node */
    hggcGraphNodeTypeMemFree     = 0x0b, /**< Memory free node */
    hggcGraphNodeTypeConditional = 0x0d, /**< Conditional node

                                              May be used to implement a conditional execution path or loop
                                              inside of a graph. The graph(s) contained within the body of the conditional node
                                              can be selectively executed or iterated upon based on the value of a conditional
                                              variable.

                                              Handles must be created in advance of creating the node
                                              using ::hggcGraphConditionalHandleCreate.

                                              The following restrictions apply to graphs which contain conditional nodes:
                                                The graph cannot be used in a child node.
                                                Only one instantiation of the graph may exist at any point in time.
                                                The graph cannot be cloned.

                                              To set the control value:

                                               In a kernel or kernels at appropriate locations in the graph, insert a call to
                                                `void hggcGraphSetConditional(hggcGraphConditionalHandle handle, unsigned int value)`.
                                               Supply a default value when creating the handle. */
    hggcGraphNodeTypeCount
};

/**
 * Child graph node parameters
 */
struct __device_builtin__ hggcChildGraphNodeParams {
    hggcGraph_t graph; /**< The child graph to clone into the node for node creation, or
                            a handle to the graph owned by the node for node query */
};

/**
 * Event record node parameters
 */
struct __device_builtin__ hggcEventRecordNodeParams {
    hggcEvent_t event; /**< The event to record when the node executes */
};

/**
 * Event wait node parameters
 */
struct __device_builtin__ hggcEventWaitNodeParams {
    hggcEvent_t event; /**< The event to wait on from the node */
};

/**
 * Graph node parameters.  See ::hggcGraphAddNode.
 */
struct __device_builtin__ hggcGraphNodeParams {
    enum hggcGraphNodeType type; /**< Type of the node */
    int reserved0[3];            /**< Reserved.  Must be zero. */

    union {
        long long                                      reserved1[29]; /**< Padding. Unused bytes must be zero. */
        struct hggcKernelNodeParamsV2                  kernel;        /**< Kernel node parameters. */
        struct hggcMemcpyNodeParams                    memcpy;        /**< Memcpy node parameters. */
        struct hggcMemsetParamsV2                      memset;        /**< Memset node parameters. */
        struct hggcHostNodeParamsV2                    host;          /**< Host node parameters. */
        struct hggcChildGraphNodeParams                graph;         /**< Child graph node parameters. */
        struct hggcEventWaitNodeParams                 eventWait;     /**< Event wait node parameters. */
        struct hggcEventRecordNodeParams               eventRecord;   /**< Event record node parameters. */
        struct hggcExternalSemaphoreSignalNodeParamsV2 extSemSignal;  /**< External semaphore signal node parameters. */
        struct hggcExternalSemaphoreWaitNodeParamsV2   extSemWait;    /**< External semaphore wait node parameters. */
        struct hggcMemAllocNodeParamsV2                alloc;         /**< Memory allocation node parameters. */
        struct hggcMemFreeNodeParams                   free;          /**< Memory free node parameters. */
        struct hggcConditionalNodeParams               conditional;   /**< Conditional node parameters. */
    };

    long long reserved2; /**< Reserved bytes. Must be zero. */
};

/**
 * Type annotations that can be applied to graph edges as part of ::hggcGraphEdgeData.
 */
typedef __device_builtin__ enum hggcGraphDependencyType_enum {
    hggcGraphDependencyTypeDefault = 0, /**< This is an ordinary dependency. */
    hggcGraphDependencyTypeProgrammatic = 1  /**< This dependency type allows the downstream node to
                                                  use \c hggcGridDependencySynchronize(). It may only be used
                                                  between kernel nodes, and must be used with either the
                                                  ::hggcGraphKernelNodePortProgrammatic or
                                                  ::hggcGraphKernelNodePortLaunchCompletion outgoing port. */
} hggcGraphDependencyType;

/**
 * Optional annotation for edges in a HGGC graph. Note, all edges implicitly have annotations and
 * default to a zero-initialized value if not specified. A zero-initialized struct indicates a
 * standard full serialization of two nodes with memory visibility.
 */
typedef __device_builtin__ struct hggcGraphEdgeData_st {
    unsigned char from_port; /**< This indicates when the dependency is triggered from the upstream
                                  node on the edge. The meaning is specfic to the node type. A value
                                  of 0 in all cases means full completion of the upstream node, with
                                  memory visibility to the downstream node or portion thereof
                                  (indicated by \c to_port).
                                  <br>
                                  Only kernel nodes define non-zero ports. A kernel node
                                  can use the following output port types:
                                  ::hggcGraphKernelNodePortDefault, ::hggcGraphKernelNodePortProgrammatic,
                                  or ::hggcGraphKernelNodePortLaunchCompletion. */
    unsigned char to_port; /**< This indicates what portion of the downstream node is dependent on
                                the upstream node or portion thereof (indicated by \c from_port). The
                                meaning is specific to the node type. A value of 0 in all cases means
                                the entirety of the downstream node is dependent on the upstream work.
                                <br>
                                Currently no node types define non-zero ports. Accordingly, this field
                                must be set to zero. */
    unsigned char type; /**< This should be populated with a value from ::hggcGraphDependencyType. (It
                             is typed as char due to compiler-specific layout of bitfields.) See
                             ::hggcGraphDependencyType. */
    unsigned char reserved[5]; /**< These bytes are unused and must be zeroed. This ensures
                                    compatibility if additional fields are added in the future. */
} hggcGraphEdgeData;

/**
 * This port activates when the kernel has finished executing.
 */
#define hggcGraphKernelNodePortDefault 0
/**
 * This port activates when all blocks of the kernel have performed hggcTriggerProgrammaticLaunchCompletion()
 * or have terminated. It must be used with edge type ::hggcGraphDependencyTypeProgrammatic. See also
 * ::hggcLaunchAttributeProgrammaticEvent.
 */
#define hggcGraphKernelNodePortProgrammatic 1
/**
 * This port activates when all blocks of the kernel have begun execution. See also
 * ::hggcLaunchAttributeLaunchCompletionEvent.
 */
#define hggcGraphKernelNodePortLaunchCompletion 2

/**
 * HGGC executable (launchable) graph
 */
typedef struct HGgraphExec_st* hggcGraphExec_t;

/**
* HGGC Graph Update error types
*/
enum __device_builtin__ hggcGraphExecUpdateResult {
    hggcGraphExecUpdateSuccess                = 0x0, /**< The update succeeded */
    hggcGraphExecUpdateError                  = 0x1, /**< The update failed for an unexpected reason which is described in the return value of the function */
    hggcGraphExecUpdateErrorTopologyChanged   = 0x2, /**< The update failed because the topology changed */
    hggcGraphExecUpdateErrorNodeTypeChanged   = 0x3, /**< The update failed because a node type changed */
    hggcGraphExecUpdateErrorFunctionChanged   = 0x4, /**< The update failed because the function of a kernel node changed (HGGC driver < 11.2) */
    hggcGraphExecUpdateErrorParametersChanged = 0x5, /**< The update failed because the parameters changed in a way that is not supported */
    hggcGraphExecUpdateErrorNotSupported      = 0x6, /**< The update failed because something about the node is not supported */
    hggcGraphExecUpdateErrorUnsupportedFunctionChange = 0x7, /**< The update failed because the function of a kernel node changed in an unsupported way */
    hggcGraphExecUpdateErrorAttributesChanged = 0x8 /**< The update failed because the node attributes changed in a way that is not supported */
};

/**
 * Graph instantiation results
*/
typedef __device_builtin__ enum hggcGraphInstantiateResult {
    hggcGraphInstantiateSuccess = 0,                       /**< Instantiation succeeded */
    hggcGraphInstantiateError = 1,                         /**< Instantiation failed for an unexpected reason which is described in the return value of the function */
    hggcGraphInstantiateInvalidStructure = 2,              /**< Instantiation failed due to invalid structure, such as cycles */
    hggcGraphInstantiateNodeOperationNotSupported = 3,     /**< Instantiation for device launch failed because the graph contained an unsupported operation */
    hggcGraphInstantiateMultipleDevicesNotSupported = 4    /**< Instantiation for device launch failed due to the nodes belonging to different contexts */
} hggcGraphInstantiateResult;

/**
 * Graph instantiation parameters
 */
typedef __device_builtin__ struct hggcGraphInstantiateParams_st
{
    unsigned long long flags;              /**< Instantiation flags */
    hggcStream_t uploadStream;             /**< Upload stream */
    hggcGraphNode_t errNode_out;           /**< The node which caused instantiation to fail, if any */
    hggcGraphInstantiateResult result_out; /**< Whether instantiation was successful.  If it failed, the reason why */
} hggcGraphInstantiateParams;

/**
 * Result information returned by hggcGraphExecUpdate
 */
typedef __device_builtin__ struct hggcGraphExecUpdateResultInfo_st {
    /**
     * Gives more specific detail when a hggc graph update fails.
     */
    enum hggcGraphExecUpdateResult result;

    /**
     * The "to node" of the error edge when the topologies do not match.
     * The error node when the error is associated with a specific node.
     * NULL when the error is generic.
     */
    hggcGraphNode_t errorNode;

    /**
     * The from node of error edge when the topologies do not match. Otherwise NULL.
     */
    hggcGraphNode_t errorFromNode;
} hggcGraphExecUpdateResultInfo;

/**
 * Flags to specify search options to be used with ::hggcGetDriverEntryPoint
 * For more details see ::cuGetProcAddress
 */
enum __device_builtin__ hggcGetDriverEntryPointFlags {
    hggcEnableDefault                = 0x0, /**< Default search mode for driver symbols. */
    hggcEnableLegacyStream           = 0x1, /**< Search for legacy versions of driver symbols. */
    hggcEnablePerThreadDefaultStream = 0x2  /**< Search for per-thread versions of driver symbols. */
};

/**
 * Enum for status from obtaining driver entry points, used with ::hggcApiGetDriverEntryPoint
 */
enum __device_builtin__ hggcDriverEntryPointQueryResult {
    hggcDriverEntryPointSuccess             = 0,  /**< Search for symbol found a match */
    hggcDriverEntryPointSymbolNotFound      = 1,  /**< Search for symbol was not found */
    hggcDriverEntryPointVersionNotSufficent = 2   /**< Search for symbol was found but version wasn't great enough */
};

/**
 * HGGC Graph debug write options
 */
enum __device_builtin__ hggcGraphDebugDotFlags {
    hggcGraphDebugDotFlagsVerbose                  = 1<<0,  /**< Output all debug data as if every debug flag is enabled */
    hggcGraphDebugDotFlagsKernelNodeParams         = 1<<2,  /**< Adds hggcKernelNodeParams to output */
    hggcGraphDebugDotFlagsMemcpyNodeParams         = 1<<3,  /**< Adds hggcMemcpy3DParms to output */
    hggcGraphDebugDotFlagsMemsetNodeParams         = 1<<4,  /**< Adds hggcMemsetParams to output */
    hggcGraphDebugDotFlagsHostNodeParams           = 1<<5,  /**< Adds hggcHostNodeParams to output */
    hggcGraphDebugDotFlagsEventNodeParams          = 1<<6,  /**< Adds hggcEvent_t handle from record and wait nodes to output */
    hggcGraphDebugDotFlagsExtSemasSignalNodeParams = 1<<7,  /**< Adds hggcExternalSemaphoreSignalNodeParams values to output */
    hggcGraphDebugDotFlagsExtSemasWaitNodeParams   = 1<<8,  /**< Adds hggcExternalSemaphoreWaitNodeParams to output */
    hggcGraphDebugDotFlagsKernelNodeAttributes     = 1<<9,  /**< Adds hggcKernelNodeAttrID values to output */
    hggcGraphDebugDotFlagsHandles                  = 1<<10  /**< Adds node handles and every kernel function handle to output */
    ,hggcGraphDebugDotFlagsConditionalNodeParams   = 1<<15,  /**< Adds hggcConditionalNodeParams to output */
};

/**
 * Flags for instantiating a graph
 */
enum __device_builtin__ hggcGraphInstantiateFlags {
    hggcGraphInstantiateFlagAutoFreeOnLaunch = 1 /**< Automatically free memory allocated in a graph before relaunching. */
  , hggcGraphInstantiateFlagUpload           = 2 /**< Automatically upload the graph after instantiation. Only supported by
                                                      ::hggcGraphInstantiateWithParams.  The upload will be performed using the
                                                      stream provided in \p instantiateParams. */
  , hggcGraphInstantiateFlagDeviceLaunch     = 4 /**< Instantiate the graph to be launchable from the device. This flag can only
                                                      be used on platforms which support unified addressing. This flag cannot be
                                                      used in conjunction with hggcGraphInstantiateFlagAutoFreeOnLaunch. */
  , hggcGraphInstantiateFlagUseNodePriority  = 8 /**< Run the graph using the per-node priority attributes rather than the
                                                      priority of the stream it is launched into. */
};

/**
 * Memory Synchronization Domain
 *
 * A kernel can be launched in a specified memory synchronization domain that affects all memory operations issued by
 * that kernel. A memory barrier issued in one domain will only order memory operations in that domain, thus eliminating
 * latency increase from memory barriers ordering unrelated traffic.
 *
 * By default, kernels are launched in domain 0. Kernel launched with ::hggcLaunchMemSyncDomainRemote will have a
 * different domain ID. User may also alter the domain ID with ::hggcLaunchMemSyncDomainMap for a specific stream /
 * graph node / kernel launch. See ::hggcLaunchAttributeMemSyncDomain, ::hggcStreamSetAttribute, ::hggcLaunchKernelEx,
 * ::hggcGraphKernelNodeSetAttribute.
 *
 * Memory operations done in kernels launched in different domains are considered system-scope distanced. In other
 * words, a GPU scoped memory synchronization is not sufficient for memory order to be observed by kernels in another
 * memory synchronization domain even if they are on the same GPU.
 */
typedef __device_builtin__ enum hggcLaunchMemSyncDomain {
    hggcLaunchMemSyncDomainDefault = 0,    /**< Launch kernels in the default domain */
    hggcLaunchMemSyncDomainRemote  = 1     /**< Launch kernels in the remote domain */
} hggcLaunchMemSyncDomain;

/**
 * Memory Synchronization Domain map
 *
 * See ::hggcLaunchMemSyncDomain.
 *
 * By default, kernels are launched in domain 0. Kernel launched with ::hggcLaunchMemSyncDomainRemote will have a
 * different domain ID. User may also alter the domain ID with ::hggcLaunchMemSyncDomainMap for a specific stream /
 * graph node / kernel launch. See ::hggcLaunchAttributeMemSyncDomainMap.
 *
 * Domain ID range is available through ::hggcDevAttrMemSyncDomainCount.
 */
typedef __device_builtin__ struct hggcLaunchMemSyncDomainMap_st {
    unsigned char default_;                /**< The default domain ID to use for designated kernels */
    unsigned char remote;                  /**< The remote domain ID to use for designated kernels */
} hggcLaunchMemSyncDomainMap;

/**
 * Launch attributes enum; used as id field of ::hggcLaunchAttribute
 */
typedef __device_builtin__ enum hggcLaunchAttributeID {
    hggcLaunchAttributeIgnore                = 0 /**< Ignored entry, for convenient composition */
  , hggcLaunchAttributeAccessPolicyWindow    = 1 /**< Valid for streams, graph nodes, launches. See
                                                    ::hggcLaunchAttributeValue::accessPolicyWindow. */
  , hggcLaunchAttributeCooperative           = 2 /**< Valid for graph nodes, launches. See
                                                    ::hggcLaunchAttributeValue::cooperative. */
  , hggcLaunchAttributeSynchronizationPolicy = 3 /**< Valid for streams. See ::hggcLaunchAttributeValue::syncPolicy. */
  , hggcLaunchAttributeClusterDimension                  = 4 /**< Valid for graph nodes, launches. See
                                                                ::hggcLaunchAttributeValue::clusterDim. */
  , hggcLaunchAttributeClusterSchedulingPolicyPreference = 5 /**< Valid for graph nodes, launches. See
                                                                ::hggcLaunchAttributeValue::clusterSchedulingPolicyPreference. */
  , hggcLaunchAttributeProgrammaticStreamSerialization   = 6 /**< Valid for launches. Setting
                                                                  ::hggcLaunchAttributeValue::programmaticStreamSerializationAllowed
                                                                  to non-0 signals that the kernel will use programmatic
                                                                  means to resolve its stream dependency, so that the
                                                                  HGGC runtime should opportunistically allow the grid's
                                                                  execution to overlap with the previous kernel in the
                                                                  stream, if that kernel requests the overlap. The
                                                                  dependent launches can choose to wait on the
                                                                  dependency using the programmatic sync
                                                                  (hggcGridDependencySynchronize() or equivalent PTX
                                                                  instructions). */
  , hggcLaunchAttributeProgrammaticEvent                 = 7 /**< Valid for launches. Set
                                                                  ::hggcLaunchAttributeValue::programmaticEvent to
                                                                  record the event. Event recorded through this launch
                                                                  attribute is guaranteed to only trigger after all
                                                                  block in the associated kernel trigger the event.  A
                                                                  block can trigger the event programmatically in a
                                                                  future HGGC release. A trigger can also be inserted at
                                                                  the beginning of each block's execution if
                                                                  triggerAtBlockStart is set to non-0. The dependent
                                                                  launches can choose to wait on the dependency using
                                                                  the programmatic sync (hggcGridDependencySynchronize()
                                                                  or equivalent PTX instructions). Note that dependents
                                                                  (including the CPU thread calling
                                                                  hggcEventSynchronize()) are not guaranteed to observe
                                                                  the release precisely when it is released. For
                                                                  example, hggcEventSynchronize() may only observe the
                                                                  event trigger long after the associated kernel has
                                                                  completed. This recording type is primarily meant for
                                                                  establishing programmatic dependency between device
                                                                  tasks. Note also this type of dependency allows, but
                                                                  does not guarantee, concurrent execution of tasks.
                                                                  <br>
                                                                  The event supplied must not be an interprocess or
                                                                  interop event. The event must disable timing (i.e.
                                                                  must be created with the ::hggcEventDisableTiming flag
                                                                  set). */
  , hggcLaunchAttributePriority              = 8 /**< Valid for streams, graph nodes, launches. See
                                                    ::hggcLaunchAttributeValue::priority. */
  , hggcLaunchAttributeMemSyncDomainMap                  = 9 /**< Valid for streams, graph nodes, launches. See
                                                                ::hggcLaunchAttributeValue::memSyncDomainMap. */
  , hggcLaunchAttributeMemSyncDomain                    = 10 /**< Valid for streams, graph nodes, launches. See
                                                                ::hggcLaunchAttributeValue::memSyncDomain. */
  , hggcLaunchAttributeLaunchCompletionEvent = 12 /**< Valid for launches. Set
                                                       ::hggcLaunchAttributeValue::launchCompletionEvent to record the
                                                       event.
                                                       <br>
                                                       Nominally, the event is triggered once all blocks of the kernel
                                                       have begun execution. Currently this is a best effort. If a kernel
                                                       B has a launch completion dependency on a kernel A, B may wait
                                                       until A is complete. Alternatively, blocks of B may begin before
                                                       all blocks of A have begun, for example:
                                                       <ul>
                                                         <li>If B can claim execution resources unavaiable to A, for
                                                             example if they run on different GPUs.
                                                         <li>If B is a higher priority than A.
                                                       </ul>
                                                       Exercise caution if such an ordering inversion could lead
                                                       to deadlock.
                                                       <br>
                                                       A launch completion event is nominally similar to a programmatic
                                                       event with \c triggerAtBlockStart set except that it is not
                                                       visible to \c hggcGridDependencySynchronize() and can be used with
                                                       compute capability less than 9.0.
                                                       <br>
                                                       The event supplied must not be an interprocess or interop event.
                                                       The event must disable timing (i.e. must be created with the
                                                       ::hggcEventDisableTiming flag set). */
} hggcLaunchAttributeID;

/**
 * Launch attributes union; used as value field of ::hggcLaunchAttribute
 */
typedef __device_builtin__ union hggcLaunchAttributeValue {
    char pad[64]; /* Pad to 64 bytes */
    struct hggcAccessPolicyWindow accessPolicyWindow; /**< Value of launch attribute ::hggcLaunchAttributeAccessPolicyWindow. */
    int cooperative; /**< Value of launch attribute ::hggcLaunchAttributeCooperative. Nonzero indicates a cooperative
                        kernel (see ::hggcLaunchCooperativeKernel). */
    enum hggcSynchronizationPolicy syncPolicy; /**< Value of launch attribute
                                                  ::hggcLaunchAttributeSynchronizationPolicy. ::hggcSynchronizationPolicy
                                                  for work queued up in this stream. */
    /**
     * Value of launch attribute ::hggcLaunchAttributeClusterDimension that
     * represents the desired cluster dimensions for the kernel. Opaque type
     * with the following fields:
     *     - \p x - The X dimension of the cluster, in blocks. Must be a divisor
     *              of the grid X dimension.
     *     - \p y - The Y dimension of the cluster, in blocks. Must be a divisor
     *              of the grid Y dimension.
     *     - \p z - The Z dimension of the cluster, in blocks. Must be a divisor
     *              of the grid Z dimension.
     */
    struct {
        unsigned int x;
        unsigned int y;
        unsigned int z;
    } clusterDim;
    enum hggcClusterSchedulingPolicy clusterSchedulingPolicyPreference; /**< Value of launch attribute
                                                                           ::hggcLaunchAttributeClusterSchedulingPolicyPreference. Cluster
                                                                           scheduling policy preference for the kernel. */
    int programmaticStreamSerializationAllowed; /**< Value of launch attribute
                                                   ::hggcLaunchAttributeProgrammaticStreamSerialization. */
    struct {
        hggcEvent_t event;       /**< Event to fire when all blocks trigger it */
        int flags;               /**< Event record flags, see ::hggcEventRecordWithFlags. Does not accept
                                    ::hggcEventRecordExternal. */
        int triggerAtBlockStart; /**< If this is set to non-0, each block launch will automatically trigger the event */
    } programmaticEvent;         /**< Value of launch attribute ::hggcLaunchAttributeProgrammaticEvent. */
    int priority; /**< Value of launch attribute ::hggcLaunchAttributePriority. Execution priority of the kernel. */
    hggcLaunchMemSyncDomainMap memSyncDomainMap; /**< Value of launch attribute
                                                    ::hggcLaunchAttributeMemSyncDomainMap. See
                                                    ::hggcLaunchMemSyncDomainMap. */
    hggcLaunchMemSyncDomain memSyncDomain;       /**< Value of launch attribute ::hggcLaunchAttributeMemSyncDomain. See
                                                    ::hggcLaunchMemSyncDomain. */
    struct {
        hggcEvent_t event; /**< Event to fire when the last block launches */
        int flags; /**< Event record flags, see ::hggcEventRecordWithFlags. Does not accept
                        ::hggcEventRecordExternal. */
    } launchCompletionEvent; /**< Value of launch attribute ::hggcLaunchAttributeLaunchCompletionEvent. */
} hggcLaunchAttributeValue;

/**
 * Launch attribute
 */
typedef __device_builtin__ struct hggcLaunchAttribute_st {
    hggcLaunchAttributeID id; /**< Attribute to set */
    char pad[8 - sizeof(hggcLaunchAttributeID)];
    hggcLaunchAttributeValue val; /**< Value of the attribute */
} hggcLaunchAttribute;

/**
 * HGGC extensible launch configuration
 */
typedef __device_builtin__ struct hggcLaunchConfig_st {
    dim3 gridDim;               /**< Grid dimensions */
    dim3 blockDim;              /**< Block dimensions */
    size_t dynamicSmemBytes;    /**< Dynamic shared-memory size per thread block in bytes */
    hggcStream_t stream;        /**< Stream identifier */
    hggcLaunchAttribute *attrs; /**< List of attributes; nullable if ::hggcLaunchConfig_t::numAttrs == 0 */
    unsigned int numAttrs;      /**< Number of attributes populated in ::hggcLaunchConfig_t::attrs */
} hggcLaunchConfig_t;

#define hggcStreamAttrID hggcLaunchAttributeID
#define hggcStreamAttributeAccessPolicyWindow    hggcLaunchAttributeAccessPolicyWindow
#define hggcStreamAttributeSynchronizationPolicy hggcLaunchAttributeSynchronizationPolicy
#define hggcStreamAttributeMemSyncDomainMap      hggcLaunchAttributeMemSyncDomainMap
#define hggcStreamAttributeMemSyncDomain         hggcLaunchAttributeMemSyncDomain
#define hggcStreamAttributePriority hggcLaunchAttributePriority

#define hggcStreamAttrValue hggcLaunchAttributeValue

#define hggcKernelNodeAttrID hggcLaunchAttributeID
#define hggcKernelNodeAttributeAccessPolicyWindow hggcLaunchAttributeAccessPolicyWindow
#define hggcKernelNodeAttributeCooperative        hggcLaunchAttributeCooperative
#define hggcKernelNodeAttributePriority           hggcLaunchAttributePriority
#define hggcKernelNodeAttributeClusterDimension                     hggcLaunchAttributeClusterDimension
#define hggcKernelNodeAttributeClusterSchedulingPolicyPreference    hggcLaunchAttributeClusterSchedulingPolicyPreference
#define hggcKernelNodeAttributeMemSyncDomainMap   hggcLaunchAttributeMemSyncDomainMap
#define hggcKernelNodeAttributeMemSyncDomain      hggcLaunchAttributeMemSyncDomain

#define hggcKernelNodeAttrValue hggcLaunchAttributeValue

enum __device_builtin__  hggcDeviceNumaConfig {
    hggcDeviceNumaConfigNone  = 0, /**< The GPU is not a NUMA node */
    hggcDeviceNumaConfigNumaNode, /**< The GPU is a NUMA node, hggcDevAttrNumaId contains its NUMA ID */
};

/** @} */
/** @} */ /* END HGGCRT_TYPES */

#undef __CUDA_DEPRECATED

#endif /* !__HGGCRT_DRIVER_TYPES_H__ */
