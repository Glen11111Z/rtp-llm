/*
 * Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.
 * All rights reserved.
 *
 * This software and the accompanying documentation are proprietary to
 * T-Head and are furnished pursuant to, and subject to, a written
 * license agreement executed between T-Head and the recipient.
 * Unauthorized copying, distribution, or disclosure in whole or in
 * part is strictly prohibited.
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS. T-HEAD EXPRESSLY
 * DISCLAIMS ALL WARRANTIES, WHETHER EXPRESS, IMPLIED, STATUTORY, OR
 * OTHERWISE, INCLUDING BUT NOT LIMITED TO WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE, AND
 * NON-INFRINGEMENT.
 *
 * IN NO EVENT SHALL T-HEAD BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES ARISING
 * OUT OF OR IN CONNECTION WITH THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGES.
 *
 * Recipients are required to retain this notice in all copies and
 * derivative works.
 */

#if !defined(__HGGCRT_DRIVER_TYPES_H__)
#define __HGGCRT_DRIVER_TYPES_H__

#include "host_defines.h"

#if !defined(USE_HGGC_RUNTIME) && !defined(__HGGCCC__)
#include "vector_types.h"
#endif

/**
 * \defgroup HGGCRT_TYPES Data types used by HGGC Runtime
 * \ingroup HGGCRT
 *
 * @{
 */

#if !defined(__HGGCCC_RTC__)
#include <limits.h>
#include <stddef.h>
#endif

#define hggcHostAllocDefault                0x00
#define hggcHostAllocPortable               0x01
#define hggcHostAllocMapped                 0x02
#define hggcHostAllocWriteCombined          0x04

#define hggcHostRegisterDefault             0x00
#define hggcHostRegisterPortable            0x01
#define hggcHostRegisterMapped              0x02
#define hggcHostRegisterIoMemory            0x04
#define hggcHostRegisterReadOnly            0x08

#define hggcPeerAccessDefault               0x00

#define hggcStreamDefault                   0x00
#define hggcStreamNonBlocking               0x01

#define hggcStreamLegacy                    ((hggcStream_t)0x1)

#define hggcStreamPerThread                 ((hggcStream_t)0x2)

#define hggcEventDefault                    0x00
#define hggcEventBlockingSync               0x01
#define hggcEventDisableTiming              0x02
#define hggcEventInterprocess               0x04

#define hggcEventRecordDefault              0x00
#define hggcEventRecordExternal             0x01

#define hggcEventWaitDefault                0x00
#define hggcEventWaitExternal               0x01

#define hggcDeviceScheduleAuto              0x00
#define hggcDeviceScheduleSpin              0x01
#define hggcDeviceScheduleYield             0x02
#define hggcDeviceScheduleBlockingSync      0x04
#define hggcDeviceBlockingSync              0x04
#define hggcDeviceScheduleMask              0x07
#define hggcDeviceMapHost                   0x08
#define hggcDeviceLmemResizeToMax           0x10
#define hggcDeviceSyncMemops                0x80
#define hggcDeviceMask                      0x1f

#define hggcArrayDefault                    0x00
#define hggcArrayLayered                    0x01
#define hggcArraySurfaceLoadStore           0x02
#define hggcArrayCubemap                    0x04
#define hggcArrayTextureGather              0x08
#define hggcArrayColorAttachment            0x20
#define hggcArraySparse                     0x40
#define hggcArrayDeferredMapping            0x80

#define hggcIpcMemLazyEnablePeerAccess      0x01

#define hggcMemAttachGlobal                 0x01
#define hggcMemAttachHost                   0x02
#define hggcMemAttachSingle                 0x04

#define hggcOccupancyDefault                0x00
#define hggcOccupancyDisableCachingOverride 0x01

#define hggcCpuDeviceId                     ((int)-1)
#define hggcInvalidDeviceId                 ((int)-2)
#define hggcInitDeviceFlagsAreValid         0x01

#if defined(__DOXYGEN_ONLY__) || defined(HGGC_ENABLE_DEPRECATED)
#define __HGGC_DEPRECATED
#elif defined(_MSC_VER)
#define __HGGC_DEPRECATED __declspec(deprecated)
#elif defined(__GNUC__)
#define __HGGC_DEPRECATED __attribute__((deprecated))
#else
#define __HGGC_DEPRECATED
#endif

#ifdef __cplusplus
enum __device_builtin__ hggcError : int
#else
enum __device_builtin__ hggcError
#endif
{

    hggcSuccess                           =      0,

    hggcErrorInvalidValue                 =     1,

    hggcErrorMemoryAllocation             =      2,

    hggcErrorInitializationError          =      3,

    hggcErrorHggcrtUnloading              =     4,

    hggcErrorProfilerDisabled             =     5,

    hggcErrorProfilerNotInitialized       =     6,

    hggcErrorProfilerAlreadyStarted       =     7,

     hggcErrorProfilerAlreadyStopped       =    8,

    hggcErrorInvalidConfiguration         =      9,

    hggcErrorVersionTranslation           =     10,

    hggcErrorInvalidPitchValue            =     12,

    hggcErrorInvalidSymbol                =     13,

    hggcErrorInvalidHostPointer           =     16,

    hggcErrorInvalidDevicePointer         =     17,

    hggcErrorInvalidTexture               =     18,

    hggcErrorInvalidTextureBinding        =     19,

    hggcErrorInvalidChannelDescriptor     =     20,

    hggcErrorInvalidMemcpyDirection       =     21,

    hggcErrorAddressOfConstant            =     22,

    hggcErrorTextureFetchFailed           =     23,

    hggcErrorTextureNotBound              =     24,

    hggcErrorSynchronizationError         =     25,

    hggcErrorInvalidFilterSetting         =     26,

    hggcErrorInvalidNormSetting           =     27,

    hggcErrorMixedDeviceExecution         =     28,

    hggcErrorNotYetImplemented            =     31,

    hggcErrorMemoryValueTooLarge          =     32,

    hggcErrorStubLibrary                  =     34,

    hggcErrorInsufficientDriver           =     35,

    hggcErrorCallRequiresNewerDriver      =     36,

    hggcErrorInvalidSurface               =     37,

    hggcErrorDuplicateVariableName        =     43,

    hggcErrorDuplicateTextureName         =     44,

    hggcErrorDuplicateSurfaceName         =     45,

    hggcErrorDevicesUnavailable           =     46,

    hggcErrorIncompatibleDriverContext    =     49,

    hggcErrorMissingConfiguration         =      52,

    hggcErrorPriorLaunchFailure           =      53,

    hggcErrorLaunchMaxDepthExceeded       =     65,

    hggcErrorLaunchFileScopedTex          =     66,

    hggcErrorLaunchFileScopedSurf         =     67,

    hggcErrorSyncDepthExceeded            =     68,

    hggcErrorLaunchPendingCountExceeded   =     69,

    hggcErrorInvalidDeviceFunction        =      98,

    hggcErrorNoDevice                     =     100,

    hggcErrorInvalidDevice                =     101,

    hggcErrorDeviceNotLicensed            =     102,

   hggcErrorSoftwareValidityNotEstablished  =     103,

    hggcErrorStartupFailure               =    127,

    hggcErrorInvalidKernelImage           =     200,

    hggcErrorDeviceUninitialized          =     201,

    hggcErrorMapBufferObjectFailed        =     205,

    hggcErrorUnmapBufferObjectFailed      =     206,

    hggcErrorArrayIsMapped                =     207,

    hggcErrorAlreadyMapped                =     208,

    hggcErrorNoKernelImageForDevice       =     209,

    hggcErrorAlreadyAcquired              =     210,

    hggcErrorNotMapped                    =     211,

    hggcErrorNotMappedAsArray             =     212,

    hggcErrorNotMappedAsPointer           =     213,

    hggcErrorECCUncorrectable             =     214,

    hggcErrorUnsupportedLimit             =     215,

    hggcErrorDeviceAlreadyInUse           =     216,

    hggcErrorPeerAccessUnsupported        =     217,

    hggcErrorInvalidTix                   =     218,

    hggcErrorIcnlinkUncorrectable         =     220,

    hggcErrorJitCompilerNotFound          =     221,

    hggcErrorUnsupportedTixVersion        =     222,

    hggcErrorJitCompilationDisabled       =     223,

    hggcErrorUnsupportedExecAffinity      =     224,

    hggcErrorUnsupportedDevSideSync       =     225,

    hggcErrorContained                    =     226,

    hggcErrorInvalidSource                =     300,

    hggcErrorFileNotFound                 =     301,

    hggcErrorSharedObjectSymbolNotFound   =     302,

    hggcErrorSharedObjectInitFailed       =     303,

    hggcErrorOperatingSystem              =     304,

    hggcErrorInvalidResourceHandle        =     400,

    hggcErrorIllegalState                 =     401,

    hggcErrorLossyQuery                   =     402,

    hggcErrorSymbolNotFound               =     500,

    hggcErrorNotReady                     =     600,

    hggcErrorIllegalAddress               =     700,

    hggcErrorLaunchOutOfResources         =      701,

    hggcErrorLaunchTimeout                =      702,

    hggcErrorLaunchIncompatibleTexturing  =     703,

    hggcErrorPeerAccessAlreadyEnabled     =     704,

    hggcErrorPeerAccessNotEnabled         =     705,

    hggcErrorSetOnActiveProcess           =     708,

    hggcErrorContextIsDestroyed           =     709,

    hggcErrorAssert                        =    710,

    hggcErrorTooManyPeers                 =     711,

    hggcErrorHostMemoryAlreadyRegistered  =     712,

    hggcErrorHostMemoryNotRegistered      =     713,

    hggcErrorHardwareStackError           =     714,

    hggcErrorIllegalInstruction           =     715,

    hggcErrorMisalignedAddress            =     716,

    hggcErrorInvalidAddressSpace          =     717,

    hggcErrorInvalidPc                    =     718,

    hggcErrorLaunchFailure                =      719,

    hggcErrorCooperativeLaunchTooLarge    =     720,

    hggcErrorTensorMemoryLeak             =     721,

    hggcErrorNotPermitted                 =     800,

    hggcErrorNotSupported                 =     801,

    hggcErrorSystemNotReady               =     802,

    hggcErrorSystemDriverMismatch         =     803,

    hggcErrorCompatNotSupportedOnDevice   =     804,

    hggcErrorMpsConnectionFailed          =     805,

    hggcErrorMpsRpcFailure                =     806,

    hggcErrorMpsServerNotReady            =     807,

    hggcErrorMpsMaxClientsReached         =     808,

    hggcErrorMpsMaxConnectionsReached     =     809,

    hggcErrorMpsClientTerminated          =     810,

    hggcErrorCdpNotSupported              =     811,

    hggcErrorCdpVersionMismatch           =     812,

    hggcErrorStreamCaptureUnsupported     =    900,

    hggcErrorStreamCaptureInvalidated     =    901,

    hggcErrorStreamCaptureMerge           =    902,

    hggcErrorStreamCaptureUnmatched       =    903,

    hggcErrorStreamCaptureUnjoined        =    904,

    hggcErrorStreamCaptureIsolation       =    905,

    hggcErrorStreamCaptureImplicit        =    906,

    hggcErrorCapturedEvent                =    907,

    hggcErrorStreamCaptureWrongThread     =    908,

    hggcErrorTimeout                      =    909,

    hggcErrorGraphExecUpdateFailure       =    910,

    hggcErrorExternalDevice               =    911,

    hggcErrorInvalidClusterSize           =    912,

    hggcErrorFunctionNotLoaded            =    913,

    hggcErrorInvalidResourceType          =    914,

    hggcErrorInvalidResourceConfiguration =    915,

    hggcErrorStreamDetached               =    917,

    hggcErrorGraphRecaptureFailure        =    918,

    hggcErrorNotImplemented               =    998,

    hggcErrorUnknown                      =    999
};

enum __device_builtin__ hggcChannelFormatKind
{
    hggcChannelFormatKindSigned                         =   0,
    hggcChannelFormatKindUnsigned                       =   1,
    hggcChannelFormatKindFloat                          =   2,
    hggcChannelFormatKindNone                           =   3,
    hggcChannelFormatKindNV12                           =   4,
    hggcChannelFormatKindUnsignedNormalized8X1          =   5,
    hggcChannelFormatKindUnsignedNormalized8X2          =   6,
    hggcChannelFormatKindUnsignedNormalized8X4          =   7,
    hggcChannelFormatKindUnsignedNormalized16X1         =   8,
    hggcChannelFormatKindUnsignedNormalized16X2         =   9,
    hggcChannelFormatKindUnsignedNormalized16X4         =   10,
    hggcChannelFormatKindSignedNormalized8X1            =   11,
    hggcChannelFormatKindSignedNormalized8X2            =   12,
    hggcChannelFormatKindSignedNormalized8X4            =   13,
    hggcChannelFormatKindSignedNormalized16X1           =   14,
    hggcChannelFormatKindSignedNormalized16X2           =   15,
    hggcChannelFormatKindSignedNormalized16X4           =   16,
    hggcChannelFormatKindUnsignedBlockCompressed1       =   17,
    hggcChannelFormatKindUnsignedBlockCompressed1SRGB   =   18,
    hggcChannelFormatKindUnsignedBlockCompressed2       =   19,
    hggcChannelFormatKindUnsignedBlockCompressed2SRGB   =   20,
    hggcChannelFormatKindUnsignedBlockCompressed3       =   21,
    hggcChannelFormatKindUnsignedBlockCompressed3SRGB   =   22,
    hggcChannelFormatKindUnsignedBlockCompressed4       =   23,
    hggcChannelFormatKindSignedBlockCompressed4         =   24,
    hggcChannelFormatKindUnsignedBlockCompressed5       =   25,
    hggcChannelFormatKindSignedBlockCompressed5         =   26,
    hggcChannelFormatKindUnsignedBlockCompressed6H      =   27,
    hggcChannelFormatKindSignedBlockCompressed6H        =   28,
    hggcChannelFormatKindUnsignedBlockCompressed7       =   29,
    hggcChannelFormatKindUnsignedBlockCompressed7SRGB   =   30,
    hggcChannelFormatKindUnsignedNormalized1010102      =   31,
    hggcChannelFormatKindUnsigned8Packed422       =   32,
    hggcChannelFormatKindUnsigned8Packed444       =   33,
    hggcChannelFormatKindUnsigned8SemiPlanar420   =   34,
    hggcChannelFormatKindUnsigned16SemiPlanar420  =   35,
    hggcChannelFormatKindUnsigned8SemiPlanar422   =   36,
    hggcChannelFormatKindUnsigned16SemiPlanar422  =   37,
    hggcChannelFormatKindUnsigned8SemiPlanar444   =   38,
    hggcChannelFormatKindUnsigned16SemiPlanar444  =   39,
    hggcChannelFormatKindUnsigned8Planar420       =   40,
    hggcChannelFormatKindUnsigned16Planar420      =   41,
    hggcChannelFormatKindUnsigned8Planar422       =   42,
    hggcChannelFormatKindUnsigned16Planar422      =   43,
    hggcChannelFormatKindUnsigned8Planar444       =   44,
    hggcChannelFormatKindUnsigned16Planar444      =   45
};

typedef __device_builtin__ struct HGdevResourceDesc_st *hggcDevResourceDesc_t;

typedef __device_builtin__ struct hggcExecutionContext_st* hggcExecutionContext_t;

struct __device_builtin__ hggcChannelFormatDesc
{
    int                        x;
    int                        y;
    int                        z;
    int                        w;
    enum hggcChannelFormatKind f;
};

typedef struct hggcArray *hggcArray_t;

typedef const struct hggcArray *hggcArray_const_t;

struct hggcArray;

typedef struct hggcMipmappedArray *hggcMipmappedArray_t;

typedef const struct hggcMipmappedArray *hggcMipmappedArray_const_t;

struct hggcMipmappedArray;

#define hggcArraySparsePropertiesSingleMipTail   0x1

struct __device_builtin__ hggcArraySparseProperties {
    struct {
        unsigned int width;
        unsigned int height;
        unsigned int depth;
    } tileExtent;
    unsigned int miptailFirstLevel;
    unsigned long long miptailSize;
    unsigned int flags;
    unsigned int reserved[4];
};

struct __device_builtin__ hggcArrayMemoryRequirements {
    size_t size;
    size_t alignment;
    unsigned int reserved[4];
};

enum __device_builtin__ hggcMemoryType
{
    hggcMemoryTypeUnregistered = 0,
    hggcMemoryTypeHost         = 1,
    hggcMemoryTypeDevice       = 2,
    hggcMemoryTypeManaged      = 3
};

enum __device_builtin__ hggcMemcpyKind
{
    hggcMemcpyHostToHost          =   0,
    hggcMemcpyHostToDevice        =   1,
    hggcMemcpyDeviceToHost        =   2,
    hggcMemcpyDeviceToDevice      =   3,
    hggcMemcpyDefault             =   4
};

struct __device_builtin__ hggcPitchedPtr
{
    void   *ptr;
    size_t  pitch;
    size_t  xsize;
    size_t  ysize;
};

struct __device_builtin__ hggcExtent
{
    size_t width;
    size_t height;
    size_t depth;
};

struct __device_builtin__ hggcPos
{
    size_t x;
    size_t y;
    size_t z;
};

struct __device_builtin__ hggcMemcpy3DParms
{
    hggcArray_t            srcArray;
    struct hggcPos         srcPos;
    struct hggcPitchedPtr  srcPtr;

    hggcArray_t            dstArray;
    struct hggcPos         dstPos;
    struct hggcPitchedPtr  dstPtr;

    struct hggcExtent      extent;
    enum hggcMemcpyKind    kind;
};

struct __device_builtin__ hggcMemcpyNodeParams {
    int flags;
    int reserved;
    hggcExecutionContext_t ctx;
    struct hggcMemcpy3DParms copyParams;
};

struct __device_builtin__ hggcMemcpy3DPeerParms
{
    hggcArray_t            srcArray;
    struct hggcPos         srcPos;
    struct hggcPitchedPtr  srcPtr;
    int                    srcDevice;

    hggcArray_t            dstArray;
    struct hggcPos         dstPos;
    struct hggcPitchedPtr  dstPtr;
    int                    dstDevice;

    struct hggcExtent      extent;
};

struct __device_builtin__  hggcMemsetParams {
    void *dst;
    size_t pitch;
    unsigned int value;
    unsigned int elementSize;
    size_t width;
    size_t height;
};

struct __device_builtin__  hggcMemsetParamsV2 {
    void *dst;
    size_t pitch;
    unsigned int value;
    unsigned int elementSize;
    size_t width;
    size_t height;
    hggcExecutionContext_t ctx;
};

enum __device_builtin__  hggcAccessProperty {
    hggcAccessPropertyNormal = 0,
    hggcAccessPropertyStreaming = 1,
    hggcAccessPropertyLlcPersisting = 2,
    hggcAccessPropertyL2Persisting = 3,
};

struct __device_builtin__ hggcAccessPolicyWindow {
    void *base_ptr;
    size_t num_bytes;
    float hitRatio;
    enum hggcAccessProperty hitProp;
    enum hggcAccessProperty missProp;
};

#ifdef _WIN32
#define HGGCRT_CB __stdcall
#else
#define HGGCRT_CB
#endif

typedef void (HGGCRT_CB *hggcHostFn_t)(void *userData);

struct __device_builtin__ hggcHostNodeParams {
    hggcHostFn_t fn;
    void* userData;
};

struct __device_builtin__ hggcHostNodeParamsV2 {
    hggcHostFn_t fn;
    void* userData;
    unsigned int syncMode;
};

enum __device_builtin__ hggcStreamCaptureStatus {
    hggcStreamCaptureStatusNone        = 0,
    hggcStreamCaptureStatusActive      = 1,
    hggcStreamCaptureStatusInvalidated = 2
};

enum __device_builtin__ hggcGraphRecaptureStatus {
    hggcGraphRecaptureEligibleForUpdate = 0,
    hggcGraphRecaptureIneligibleForUpdate = 1,
    hggcGraphRecaptureError = 2,
};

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

enum __device_builtin__ hggcClusterSchedulingPolicy {
    hggcClusterSchedulingPolicyDefault       = 0,
    hggcClusterSchedulingPolicySpread        = 1,
    hggcClusterSchedulingPolicyLoadBalancing = 2
};

enum __device_builtin__ hggcStreamUpdateCaptureDependenciesFlags {
    hggcStreamAddCaptureDependencies = 0x0,
    hggcStreamSetCaptureDependencies = 0x1
};

enum __device_builtin__ hggcUserObjectFlags {
    hggcUserObjectNoDestructorSync = 0x1
};

enum __device_builtin__ hggcUserObjectRetainFlags {
    hggcGraphUserObjectMove = 0x1
};

enum __device_builtin__ hggcHostTaskSyncMode {
    hggcHostTaskBlocking = 0x0,
    hggcHostTaskSpinWait = 0x1
};

struct hggcGraphicsResource;

enum __device_builtin__ hggcGraphicsRegisterFlags
{
    hggcGraphicsRegisterFlagsNone             = 0,
    hggcGraphicsRegisterFlagsReadOnly         = 1,
    hggcGraphicsRegisterFlagsWriteDiscard     = 2,
    hggcGraphicsRegisterFlagsSurfaceLoadStore = 4,
    hggcGraphicsRegisterFlagsTextureGather    = 8
};

enum __device_builtin__ hggcGraphicsMapFlags
{
    hggcGraphicsMapFlagsNone         = 0,
    hggcGraphicsMapFlagsReadOnly     = 1,
    hggcGraphicsMapFlagsWriteDiscard = 2
};

enum __device_builtin__ hggcGraphicsCubeFace
{
    hggcGraphicsCubeFacePositiveX = 0x00,
    hggcGraphicsCubeFaceNegativeX = 0x01,
    hggcGraphicsCubeFacePositiveY = 0x02,
    hggcGraphicsCubeFaceNegativeY = 0x03,
    hggcGraphicsCubeFacePositiveZ = 0x04,
    hggcGraphicsCubeFaceNegativeZ = 0x05
};

enum __device_builtin__ hggcResourceType
{
    hggcResourceTypeArray          = 0x00,
    hggcResourceTypeMipmappedArray = 0x01,
    hggcResourceTypeLinear         = 0x02,
    hggcResourceTypePitch2D        = 0x03
};

enum __device_builtin__ hggcResourceViewFormat
{
    hggcResViewFormatNone                      = 0x00,
    hggcResViewFormatUnsignedChar1             = 0x01,
    hggcResViewFormatUnsignedChar2             = 0x02,
    hggcResViewFormatUnsignedChar4             = 0x03,
    hggcResViewFormatSignedChar1               = 0x04,
    hggcResViewFormatSignedChar2               = 0x05,
    hggcResViewFormatSignedChar4               = 0x06,
    hggcResViewFormatUnsignedShort1            = 0x07,
    hggcResViewFormatUnsignedShort2            = 0x08,
    hggcResViewFormatUnsignedShort4            = 0x09,
    hggcResViewFormatSignedShort1              = 0x0a,
    hggcResViewFormatSignedShort2              = 0x0b,
    hggcResViewFormatSignedShort4              = 0x0c,
    hggcResViewFormatUnsignedInt1              = 0x0d,
    hggcResViewFormatUnsignedInt2              = 0x0e,
    hggcResViewFormatUnsignedInt4              = 0x0f,
    hggcResViewFormatSignedInt1                = 0x10,
    hggcResViewFormatSignedInt2                = 0x11,
    hggcResViewFormatSignedInt4                = 0x12,
    hggcResViewFormatHalf1                     = 0x13,
    hggcResViewFormatHalf2                     = 0x14,
    hggcResViewFormatHalf4                     = 0x15,
    hggcResViewFormatFloat1                    = 0x16,
    hggcResViewFormatFloat2                    = 0x17,
    hggcResViewFormatFloat4                    = 0x18,
    hggcResViewFormatUnsignedBlockCompressed1  = 0x19,
    hggcResViewFormatUnsignedBlockCompressed2  = 0x1a,
    hggcResViewFormatUnsignedBlockCompressed3  = 0x1b,
    hggcResViewFormatUnsignedBlockCompressed4  = 0x1c,
    hggcResViewFormatSignedBlockCompressed4    = 0x1d,
    hggcResViewFormatUnsignedBlockCompressed5  = 0x1e,
    hggcResViewFormatSignedBlockCompressed5    = 0x1f,
    hggcResViewFormatUnsignedBlockCompressed6H = 0x20,
    hggcResViewFormatSignedBlockCompressed6H   = 0x21,
    hggcResViewFormatUnsignedBlockCompressed7  = 0x22
};

struct __device_builtin__ hggcResourceDesc {
    enum hggcResourceType resType;

    union {
        struct {
            hggcArray_t array;
        } array;
        struct {
            hggcMipmappedArray_t mipmap;
        } mipmap;
        struct {
            void *devPtr;
            struct hggcChannelFormatDesc desc;
            size_t sizeInBytes;
        } linear;
        struct {
            void *devPtr;
            struct hggcChannelFormatDesc desc;
            size_t width;
            size_t height;
            size_t pitchInBytes;
        } pitch2D;
        struct {
            int reserved[32];
        } reserved;
    } res;

    unsigned int flags;
};

struct __device_builtin__ hggcResourceViewDesc
{
    enum hggcResourceViewFormat format;
    size_t                      width;
    size_t                      height;
    size_t                      depth;
    unsigned int                firstMipmapLevel;
    unsigned int                lastMipmapLevel;
    unsigned int                firstLayer;
    unsigned int                lastLayer;
    unsigned int                reserved[16];
};

typedef __device_builtin__ enum hggcSharedMemoryMode {
    hggcSharedMemoryModeDefault = 0,
    hggcSharedMemoryModeRequirePortable = 1,
    hggcSharedMemoryModeAllowNonPortable = 2,
} hggcSharedMemoryMode;

struct __device_builtin__ hggcPointerAttributes
{

    enum hggcMemoryType type;

    int device;

    void *devicePointer;

    void *hostPointer;

    long reserved[8];
};

struct __device_builtin__ hggcFuncAttributes
{

   size_t sharedSizeBytes;

   size_t constSizeBytes;

   size_t localSizeBytes;

   int maxThreadsPerBlock;

   int numRegs;

   int tixVersion;

   int binaryVersion;

   int cacheModeCA;

   int maxDynamicSharedSizeBytes;

   int preferredShmemCarveout;

   int clusterDimMustBeSet;

   int requiredClusterWidth;
   int requiredClusterHeight;
   int requiredClusterDepth;

   int clusterSchedulingPolicyPreference;

   int nonPortableClusterSizeAllowed;

   int deviceNodeUpdateStatus;

   int reserved1;

   int reserved[14];
};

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

enum __device_builtin__ hggcFuncAttribute
{
    hggcFuncAttributeMaxDynamicSharedMemorySize = 8,
    hggcFuncAttributePreferredSharedMemoryCarveout = 9,
    hggcFuncAttributeClusterDimMustBeSet = 10,
    hggcFuncAttributeRequiredClusterWidth = 11,
    hggcFuncAttributeRequiredClusterHeight = 12,
    hggcFuncAttributeRequiredClusterDepth = 13,
    hggcFuncAttributeNonPortableClusterSizeAllowed = 14,
    hggcFuncAttributeClusterSchedulingPolicyPreference = 15,
    hggcFuncAttributeDispatchStrategy   = 128,
    hggcFuncAttributeBlockAgeEn         = 129,
    hggcFuncAttributeDispatchMask       = 130,
    hggcFuncAttributeMax
};

enum __device_builtin__ hggcFuncCache
{
    hggcFuncCachePreferNone   = 0,
    hggcFuncCachePreferShared = 1,
    hggcFuncCachePreferL1     = 2,
    hggcFuncCachePreferEqual  = 3
};

enum __device_builtin__ hggcSharedMemConfig
{
    hggcSharedMemBankSizeDefault   = 0,
    hggcSharedMemBankSizeFourByte  = 1,
    hggcSharedMemBankSizeEightByte = 2
};

enum __device_builtin__ hggcSharedCarveout {
    hggcSharedmemCarveoutDefault      = -1,
    hggcSharedmemCarveoutMaxShared    = 100,
    hggcSharedmemCarveoutMaxL1        = 0
};

enum __device_builtin__ hggcComputeMode
{
    hggcComputeModeDefault          = 0,
    hggcComputeModeExclusive        = 1,
    hggcComputeModeProhibited       = 2,
    hggcComputeModeExclusiveProcess = 3
};

enum __device_builtin__ hggcLimit
{
    hggcLimitStackSize                    = 0x00,
    hggcLimitPrintfFifoSize               = 0x01,
    hggcLimitMallocHeapSize               = 0x02,
    hggcLimitDevRuntimeSyncDepth          = 0x03,
    hggcLimitDevRuntimePendingLaunchCount = 0x04,
    hggcLimitMaxL2FetchGranularity        = 0x05,
    hggcLimitPersistingL2CacheSize        = 0x06,
};

enum __device_builtin__ hggcMemoryAdvise
{
    hggcMemAdviseSetReadMostly          = 1,
    hggcMemAdviseUnsetReadMostly        = 2,
    hggcMemAdviseSetPreferredLocation   = 3,
    hggcMemAdviseUnsetPreferredLocation = 4,
    hggcMemAdviseSetAccessedBy          = 5,
    hggcMemAdviseUnsetAccessedBy        = 6
};

enum __device_builtin__ hggcMemRangeAttribute
{
    hggcMemRangeAttributeReadMostly               = 1,
    hggcMemRangeAttributePreferredLocation        = 2,
    hggcMemRangeAttributeAccessedBy               = 3,
    hggcMemRangeAttributeLastPrefetchLocation     = 4,
    hggcMemRangeAttributePreferredLocationType    = 5,
    hggcMemRangeAttributePreferredLocationId      = 6,
    hggcMemRangeAttributeLastPrefetchLocationType = 7,
    hggcMemRangeAttributeLastPrefetchLocationId   = 8
};

enum __device_builtin__ hggcFlushGPUDirectRDMAWritesOptions {
    hggcFlushGPUDirectRDMAWritesOptionHost   = 1<<0,
    hggcFlushGPUDirectRDMAWritesOptionMemOps = 1<<1
};

enum __device_builtin__ hggcGPUDirectRDMAWritesOrdering {
    hggcGPUDirectRDMAWritesOrderingNone       = 0,
    hggcGPUDirectRDMAWritesOrderingOwner      = 100,
    hggcGPUDirectRDMAWritesOrderingAllDevices = 200
};

enum __device_builtin__ hggcFlushGPUDirectRDMAWritesScope {
    hggcFlushGPUDirectRDMAWritesToOwner      = 100,
    hggcFlushGPUDirectRDMAWritesToAllDevices = 200
};

enum __device_builtin__ hggcFlushGPUDirectRDMAWritesTarget {
    hggcFlushGPUDirectRDMAWritesTargetCurrentDevice
};

enum __device_builtin__ hggcOutputMode
{
    hggcKeyValuePair    = 0x00,
    hggcCSV             = 0x01
};

enum __device_builtin__ hggcDeviceAttr
{
    hggcDevAttrMaxThreadsPerBlock             = 1,
    hggcDevAttrMaxBlockDimX                   = 2,
    hggcDevAttrMaxBlockDimY                   = 3,
    hggcDevAttrMaxBlockDimZ                   = 4,
    hggcDevAttrMaxGridDimX                    = 5,
    hggcDevAttrMaxGridDimY                    = 6,
    hggcDevAttrMaxGridDimZ                    = 7,
    hggcDevAttrMaxSharedMemoryPerBlock        = 8,
    hggcDevAttrTotalConstantMemory            = 9,
    hggcDevAttrWarpSize                       = 10,
    hggcDevAttrMaxPitch                       = 11,
    hggcDevAttrMaxRegistersPerBlock           = 12,
    hggcDevAttrClockRate                      = 13,
    hggcDevAttrTextureAlignment               = 14,
    hggcDevAttrGpuOverlap                     = 15,
    hggcDevAttrMultiProcessorCount            = 16,
    hggcDevAttrKernelExecTimeout              = 17,
    hggcDevAttrIntegrated                     = 18,
    hggcDevAttrCanMapHostMemory               = 19,
    hggcDevAttrComputeMode                    = 20,
    hggcDevAttrMaxTexture1DWidth              = 21,
    hggcDevAttrMaxTexture2DWidth              = 22,
    hggcDevAttrMaxTexture2DHeight             = 23,
    hggcDevAttrMaxTexture3DWidth              = 24,
    hggcDevAttrMaxTexture3DHeight             = 25,
    hggcDevAttrMaxTexture3DDepth              = 26,
    hggcDevAttrMaxTexture2DLayeredWidth       = 27,
    hggcDevAttrMaxTexture2DLayeredHeight      = 28,
    hggcDevAttrMaxTexture2DLayeredLayers      = 29,
    hggcDevAttrSurfaceAlignment               = 30,
    hggcDevAttrConcurrentKernels              = 31,
    hggcDevAttrEccEnabled                     = 32,
    hggcDevAttrPciBusId                       = 33,
    hggcDevAttrPciDeviceId                    = 34,
    hggcDevAttrTccDriver                      = 35,
    hggcDevAttrMemoryClockRate                = 36,
    hggcDevAttrGlobalMemoryBusWidth           = 37,
    hggcDevAttrL2CacheSize                    = 38,
    hggcDevAttrMaxThreadsPerMultiProcessor    = 39,
    hggcDevAttrAsyncEngineCount               = 40,
    hggcDevAttrUnifiedAddressing              = 41,
    hggcDevAttrMaxTexture1DLayeredWidth       = 42,
    hggcDevAttrMaxTexture1DLayeredLayers      = 43,
    hggcDevAttrMaxTexture2DGatherWidth        = 45,
    hggcDevAttrMaxTexture2DGatherHeight       = 46,
    hggcDevAttrMaxTexture3DWidthAlt           = 47,
    hggcDevAttrMaxTexture3DHeightAlt          = 48,
    hggcDevAttrMaxTexture3DDepthAlt           = 49,
    hggcDevAttrPciDomainId                    = 50,
    hggcDevAttrTexturePitchAlignment          = 51,
    hggcDevAttrMaxTextureCubemapWidth         = 52,
    hggcDevAttrMaxTextureCubemapLayeredWidth  = 53,
    hggcDevAttrMaxTextureCubemapLayeredLayers = 54,
    hggcDevAttrMaxSurface1DWidth              = 55,
    hggcDevAttrMaxSurface2DWidth              = 56,
    hggcDevAttrMaxSurface2DHeight             = 57,
    hggcDevAttrMaxSurface3DWidth              = 58,
    hggcDevAttrMaxSurface3DHeight             = 59,
    hggcDevAttrMaxSurface3DDepth              = 60,
    hggcDevAttrMaxSurface1DLayeredWidth       = 61,
    hggcDevAttrMaxSurface1DLayeredLayers      = 62,
    hggcDevAttrMaxSurface2DLayeredWidth       = 63,
    hggcDevAttrMaxSurface2DLayeredHeight      = 64,
    hggcDevAttrMaxSurface2DLayeredLayers      = 65,
    hggcDevAttrMaxSurfaceCubemapWidth         = 66,
    hggcDevAttrMaxSurfaceCubemapLayeredWidth  = 67,
    hggcDevAttrMaxSurfaceCubemapLayeredLayers = 68,
    hggcDevAttrMaxTexture1DLinearWidth        = 69,
    hggcDevAttrMaxTexture2DLinearWidth        = 70,
    hggcDevAttrMaxTexture2DLinearHeight       = 71,
    hggcDevAttrMaxTexture2DLinearPitch        = 72,
    hggcDevAttrMaxTexture2DMipmappedWidth     = 73,
    hggcDevAttrMaxTexture2DMipmappedHeight    = 74,
    hggcDevAttrComputeCapabilityMajor         = 75,
    hggcDevAttrComputeCapabilityMinor         = 76,
    hggcDevAttrMaxTexture1DMipmappedWidth     = 77,
    hggcDevAttrStreamPrioritiesSupported      = 78,
    hggcDevAttrGlobalL1CacheSupported         = 79,
    hggcDevAttrLocalL1CacheSupported          = 80,
    hggcDevAttrMaxSharedMemoryPerMultiprocessor = 81,
    hggcDevAttrMaxRegistersPerMultiprocessor  = 82,
    hggcDevAttrManagedMemory                  = 83,
    hggcDevAttrIsMultiGpuBoard                = 84,
    hggcDevAttrMultiGpuBoardGroupID           = 85,
    hggcDevAttrHostNativeAtomicSupported      = 86,
    hggcDevAttrSingleToDoublePrecisionPerfRatio = 87,
    hggcDevAttrPageableMemoryAccess           = 88,
    hggcDevAttrConcurrentManagedAccess        = 89,
    hggcDevAttrComputePreemptionSupported     = 90,
    hggcDevAttrCanUseHostPointerForRegisteredMem = 91,
    hggcDevAttrReserved92                     = 92,
    hggcDevAttrReserved93                     = 93,
    hggcDevAttrReserved94                     = 94,
    hggcDevAttrCooperativeLaunch              = 95,
    hggcDevAttrReserved96                     = 96,
    hggcDevAttrMaxSharedMemoryPerBlockOptin   = 97,
    hggcDevAttrCanFlushRemoteWrites           = 98,
    hggcDevAttrHostRegisterSupported          = 99,
    hggcDevAttrPageableMemoryAccessUsesHostPageTables = 100,
    hggcDevAttrDirectManagedMemAccessFromHost = 101,
    hggcDevAttrMaxBlocksPerMultiprocessor     = 106,
    hggcDevAttrMaxPersistingL2CacheSize       = 108,
    hggcDevAttrMaxAccessPolicyWindowSize      = 109,
    hggcDevAttrReservedSharedMemoryPerBlock   = 111,
    hggcDevAttrSparseHggcArraySupported       = 112,
    hggcDevAttrHostRegisterReadOnlySupported  = 113,
    hggcDevAttrTimelineSemaphoreInteropSupported = 114,
    hggcDevAttrMemoryPoolsSupported           = 115,
    hggcDevAttrGPUDirectRDMASupported         = 116,
    hggcDevAttrGPUDirectRDMAFlushWritesOptions = 117,
    hggcDevAttrGPUDirectRDMAWritesOrdering    = 118,
    hggcDevAttrMemoryPoolSupportedHandleTypes = 119,
    hggcDevAttrClusterLaunch                  = 120,
    hggcDevAttrDeferredMappingHggcArraySupported = 121,
    hggcDevAttrReserved122                    = 122,
    hggcDevAttrReserved123                    = 123,
    hggcDevAttrReserved124                    = 124,
    hggcDevAttrIpcEventSupport                = 125,
    hggcDevAttrMemSyncDomainCount             = 126,
    hggcDevAttrReserved127                    = 127,
    hggcDevAttrReserved128                    = 128,
    hggcDevAttrReserved129                    = 129,
    hggcDevAttrNumaConfig                     = 130,
    hggcDevAttrNumaId                         = 131,
    hggcDevAttrReserved132                    = 132,
    hggcDevAttrMpsEnabled                     = 133,
    hggcDevAttrHostNumaId                     = 134,
    hggcDevAttrD3D12CigSupported              = 135,
    hggcDevAttrVulkanCigSupported             = 138,
    hggcDevAttrGpuPciDeviceId                 = 139,
    hggcDevAttrGpuPciSubsystemId              = 140,
    hggcDevAttrReserved141                    = 141,
    hggcDevAttrHostNumaMemoryPoolsSupported   = 142,
    hggcDevAttrHostNumaMultinodeIpcSupported  = 143,
    hggcDevAttrHostMemoryPoolsSupported       = 144,
    hggcDevAttrReserved145                    = 145,
    hggcDevAttrOnlyPartialHostNativeAtomicSupported = 147,
    hggcDevAttrAtomicReductionSupported       = 148,
    hggcDevAttrCigStreamsSupported            = 151,

    hggcDevAttrMax
    , hggcDevAttrPrivateStart                 = 200
    , hggcDevAttrMaxPersistentL2CacheSize     = 200
    , hggcDevAttrPpuId                        = 201
    , hggcDevAttrDispatchMask                 = 202
    , hggcDevAttrPrivateEnd
};

enum __device_builtin__ hggcMemPoolAttr
{

    hggcMemPoolReuseFollowEventDependencies   = 0x1,

    hggcMemPoolReuseAllowOpportunistic        = 0x2,

    hggcMemPoolReuseAllowInternalDependencies = 0x3,

    hggcMemPoolAttrReleaseThreshold           = 0x4,

    hggcMemPoolAttrReservedMemCurrent         = 0x5,

    hggcMemPoolAttrReservedMemHigh            = 0x6,

    hggcMemPoolAttrUsedMemCurrent             = 0x7,

    hggcMemPoolAttrUsedMemHigh                = 0x8,

    hggcMemPoolAttrAllocationType = 0x9,

    hggcMemPoolAttrExportHandleTypes = 0xA,

    hggcMemPoolAttrLocationId = 0xB,

    hggcMemPoolAttrLocationType = 0xC,

    hggcMemPoolAttrMaxPoolSize = 0xD,

    hggcMemPoolAttrHwDecompressEnabled = 0xE,
};

enum __device_builtin__ hggcMemLocationType {
    hggcMemLocationTypeInvalid = 0,
    hggcMemLocationTypeNone = 0,
    hggcMemLocationTypeDevice = 1,
    hggcMemLocationTypeHost = 2
    , hggcMemLocationTypeHostNuma = 3
    , hggcMemLocationTypeHostNumaCurrent = 4
    , hggcMemLocationTypeInvisible = 5
};

struct __device_builtin__ hggcMemLocation {
    enum hggcMemLocationType type;
    union {
        int id;
    };
};

enum __device_builtin__ hggcMemAccessFlags {
    hggcMemAccessFlagsProtNone      = 0,
    hggcMemAccessFlagsProtRead      = 1,
    hggcMemAccessFlagsProtReadWrite = 3
};

struct __device_builtin__ hggcMemAccessDesc {
    struct hggcMemLocation  location;
    enum hggcMemAccessFlags flags;
};

enum __device_builtin__ hggcMemAllocationType {
    hggcMemAllocationTypeInvalid = 0x0,

    hggcMemAllocationTypePinned  = 0x1,

    hggcMemAllocationTypeManaged = 0x2,
    hggcMemAllocationTypeMax     = 0x7FFFFFFF
};

enum __device_builtin__ hggcMemAllocationHandleType {
    hggcMemHandleTypeNone                    = 0x0,
    hggcMemHandleTypePosixFileDescriptor     = 0x1,
    hggcMemHandleTypeWin32                   = 0x2,
    hggcMemHandleTypeWin32Kmt                = 0x4,
    hggcMemHandleTypeFabric                  = 0x8
};

#define hggcMemPoolCreateUsageHwDecompress 0x2

struct __device_builtin__ hggcMemPoolProps {
    enum hggcMemAllocationType         allocType;
    enum hggcMemAllocationHandleType   handleTypes;
    struct hggcMemLocation             location;

    void                              *win32SecurityAttributes;
    size_t                             maxSize;
    unsigned short                     usage;
    unsigned char                      reserved[54];
};

struct __device_builtin__ hggcMemPoolPtrExportData {
    unsigned char reserved[64];
};

struct __device_builtin__ hggcMemAllocNodeParams {

    struct hggcMemPoolProps         poolProps;
    const struct hggcMemAccessDesc *accessDescs;
    size_t                          accessDescCount;
    size_t                          bytesize;
    void                           *dptr;
};

struct __device_builtin__ hggcMemAllocNodeParamsV2 {

    struct hggcMemPoolProps         poolProps;
    const struct hggcMemAccessDesc *accessDescs;
    size_t                          accessDescCount;
    size_t                          bytesize;
    void                           *dptr;
};

struct __device_builtin__ hggcMemFreeNodeParams {
    void *dptr;
};

enum __device_builtin__ hggcGraphMemAttributeType {

    hggcGraphMemAttrUsedMemCurrent      = 0x0,

    hggcGraphMemAttrUsedMemHigh         = 0x1,

    hggcGraphMemAttrReservedMemCurrent  = 0x2,

    hggcGraphMemAttrReservedMemHigh     = 0x3
};

enum __device_builtin__ hggcMemcpyFlags {
    hggcMemcpyFlagDefault                  = 0x0,

    hggcMemcpyFlagPreferOverlapWithCompute = 0x1
};

enum __device_builtin__ hggcMemcpySrcAccessOrder {

    hggcMemcpySrcAccessOrderInvalid       = 0x0,

    hggcMemcpySrcAccessOrderStream        = 0x1,

    hggcMemcpySrcAccessOrderDuringApiCall = 0x2,

    hggcMemcpySrcAccessOrderAny           = 0x3,

    hggcMemcpySrcAccessOrderMax           = 0x7FFFFFFF
};

struct __device_builtin__ hggcMemcpyAttributes {
    enum hggcMemcpySrcAccessOrder srcAccessOrder;
    struct hggcMemLocation srcLocHint;
    struct hggcMemLocation dstLocHint;
    unsigned int flags;
};

enum __device_builtin__ hggcMemcpy3DOperandType {
    hggcMemcpyOperandTypePointer = 0x1,
    hggcMemcpyOperandTypeArray = 0x2,
    hggcMemcpyOperandTypeMax = 0x7FFFFFFF
};

struct __device_builtin__ hggcOffset3D {
    size_t x;
    size_t y;
    size_t z;
};

struct __device_builtin__ hggcMemcpy3DOperand {
    enum hggcMemcpy3DOperandType type;
    union {

        struct {
            void *ptr;
            size_t rowLength;
            size_t layerHeight;
            struct hggcMemLocation locHint;
        } ptr;

        struct {
            hggcArray_t array;
            struct hggcOffset3D offset;
        } array;
    } op;
};

struct __device_builtin__ hggcMemcpy3DBatchOp {
    struct hggcMemcpy3DOperand src;
    struct hggcMemcpy3DOperand dst;
    struct hggcExtent extent;
    enum hggcMemcpySrcAccessOrder srcAccessOrder;
    unsigned int flags;
};

enum __device_builtin__ hggcDeviceP2PAttr {
    hggcDevP2PAttrPerformanceRank              = 1,
    hggcDevP2PAttrAccessSupported              = 2,
    hggcDevP2PAttrNativeAtomicSupported        = 3,
    hggcDevP2PAttrHggcArrayAccessSupported     = 4
    ,
    hggcDevP2PAttrOnlyPartialNativeAtomicSupported = 5

};

enum __device_builtin__ hggcAtomicOperation {
    hggcAtomicOperationIntegerAdd          = 0,
    hggcAtomicOperationIntegerMin          = 1,
    hggcAtomicOperationIntegerMax          = 2,
    hggcAtomicOperationIntegerIncrement    = 3,
    hggcAtomicOperationIntegerDecrement    = 4,
    hggcAtomicOperationAnd                 = 5,
    hggcAtomicOperationOr                  = 6,
    hggcAtomicOperationXOR                 = 7,
    hggcAtomicOperationExchange            = 8,
    hggcAtomicOperationCAS                 = 9,
    hggcAtomicOperationFloatAdd            = 10,
    hggcAtomicOperationFloatMin            = 11,
    hggcAtomicOperationFloatMax            = 12,
};

enum __device_builtin__ hggcAtomicOperationCapability {
    hggcAtomicCapabilitySigned          = 1u<<0,
    hggcAtomicCapabilityUnsigned        = 1u<<1,
    hggcAtomicCapabilityReduction       = 1u<<2,
    hggcAtomicCapabilityScalar32        = 1u<<3,
    hggcAtomicCapabilityScalar64        = 1u<<4,
    hggcAtomicCapabilityScalar128       = 1u<<5,
    hggcAtomicCapabilityVector32x4      = 1u<<6,
};

#ifndef HG_UUID_HAS_BEEN_DEFINED
#define HG_UUID_HAS_BEEN_DEFINED
struct __device_builtin__ HGuuid_st {
    char bytes[16];
};
typedef __device_builtin__ struct HGuuid_st HGuuid;
#endif
typedef __device_builtin__ struct HGuuid_st hggcUUID_t;

struct __device_builtin__ hggcDeviceProp
{
    char         name[256];
    hggcUUID_t   uuid;
    char         luid[8];
    unsigned int luidDeviceNodeMask;
    size_t       totalGlobalMem;
    size_t       sharedMemPerBlock;
    int          regsPerBlock;
    int          warpSize;
    size_t       memPitch;
    int          maxThreadsPerBlock;
    int          maxThreadsDim[3];
    int          maxGridSize[3];
    size_t       totalConstMem;
    int          major;
    int          minor;
    size_t       textureAlignment;
    size_t       texturePitchAlignment;
    int          multiProcessorCount;
    int          integrated;
    int          canMapHostMemory;
    int          maxTexture1D;
    int          maxTexture1DMipmap;
    int          maxTexture2D[2];
    int          maxTexture2DMipmap[2];
    int          maxTexture2DLinear[3];
    int          maxTexture2DGather[2];
    int          maxTexture3D[3];
    int          maxTexture3DAlt[3];
    int          maxTextureCubemap;
    int          maxTexture1DLayered[2];
    int          maxTexture2DLayered[3];
    int          maxTextureCubemapLayered[2];
    int          maxSurface1D;
    int          maxSurface2D[2];
    int          maxSurface3D[3];
    int          maxSurface1DLayered[2];
    int          maxSurface2DLayered[3];
    int          maxSurfaceCubemap;
    int          maxSurfaceCubemapLayered[2];
    size_t       surfaceAlignment;
    int          concurrentKernels;
    int          ECCEnabled;
    int          pciBusID;
    int          pciDeviceID;
    int          pciDomainID;
    int          tccDriver;
    int          asyncEngineCount;
    int          unifiedAddressing;
    int          memoryBusWidth;
    int          l2CacheSize;
    int          persistingL2CacheMaxSize;
    int          maxThreadsPerMultiProcessor;
    int          streamPrioritiesSupported;
    int          globalL1CacheSupported;
    int          localL1CacheSupported;
    size_t       sharedMemPerMultiprocessor;
    int          regsPerMultiprocessor;
    int          managedMemory;
    int          isMultiGpuBoard;
    int          multiGpuBoardGroupID;
    int          hostNativeAtomicSupported;
    int          pageableMemoryAccess;
    int          concurrentManagedAccess;
    int          computePreemptionSupported;
    int          canUseHostPointerForRegisteredMem;
    int          cooperativeLaunch;
    size_t       sharedMemPerBlockOptin;
    int          pageableMemoryAccessUsesHostPageTables;
    int          directManagedMemAccessFromHost;
    int          maxBlocksPerMultiProcessor;
    int          accessPolicyMaxWindowSize;
    size_t       reservedSharedMemPerBlock;
    int          hostRegisterSupported;
    int          sparseHggcArraySupported;
    int          hostRegisterReadOnlySupported;
    int          timelineSemaphoreInteropSupported;
    int          memoryPoolsSupported;
    int          gpuDirectRDMASupported;
    unsigned int gpuDirectRDMAFlushWritesOptions;
    int          gpuDirectRDMAWritesOrdering;
    unsigned int memoryPoolSupportedHandleTypes;
    int          deferredMappingHggcArraySupported;
    int          ipcEventSupported;
    int          clusterLaunch;
    int          unifiedFunctionPointers;
    int          deviceNumaConfig;
    int          deviceNumaId;
    int          mpsEnabled;
    int          hostNumaId;
    unsigned int gpuPciDeviceID;
    unsigned int gpuPciSubsystemID;
    int          hostNumaMultinodeIpcSupported;
    int          reserved[56];
};

#define HGGC_IPC_HANDLE_SIZE 64

typedef __device_builtin__ struct __device_builtin__ hggcIpcEventHandle_st
{
    char reserved[HGGC_IPC_HANDLE_SIZE];
}hggcIpcEventHandle_t;

typedef __device_builtin__ struct __device_builtin__ hggcIpcMemHandle_st
{
    char reserved[HGGC_IPC_HANDLE_SIZE];
}hggcIpcMemHandle_t;

typedef __device_builtin__ struct __device_builtin__ hggcMemFabricHandle_st
{
    char reserved[HGGC_IPC_HANDLE_SIZE];
}hggcMemFabricHandle_t;

enum __device_builtin__ hggcExternalMemoryHandleType {

    hggcExternalMemoryHandleTypeOpaqueFd         = 1,

    hggcExternalMemoryHandleTypeOpaqueWin32      = 2,

    hggcExternalMemoryHandleTypeOpaqueWin32Kmt   = 3,

    hggcExternalMemoryHandleTypeD3D12Heap        = 4,

    hggcExternalMemoryHandleTypeD3D12Resource    = 5,

    hggcExternalMemoryHandleTypeD3D11Resource    = 6,

    hggcExternalMemoryHandleTypeD3D11ResourceKmt = 7,

    hggcExternalMemoryHandleTypeHgSciBuf         = 8
};

#define hggcExternalMemoryDedicated   0x1

#define hggcExternalSemaphoreSignalSkipHgSciBufMemSync     0x01

#define hggcExternalSemaphoreWaitSkipHgSciBufMemSync       0x02

#define hggcHgSciSyncAttrSignal       0x1

#define hggcHgSciSyncAttrWait         0x2

struct __device_builtin__ hggcExternalMemoryHandleDesc {

    enum  hggcExternalMemoryHandleType type;
    union {

        int fd;

        struct {

            void *handle;

            const void *name;
        } win32;

        const void *hgSciBufObject;
    } handle;

    unsigned long long size;

    unsigned int flags;

    unsigned int reserved[16];
};

struct __device_builtin__ hggcExternalMemoryBufferDesc {

    unsigned long long offset;

    unsigned long long size;

    unsigned int flags;

    unsigned int reserved[16];
};

struct __device_builtin__ hggcExternalMemoryMipmappedArrayDesc {

    unsigned long long offset;

    struct hggcChannelFormatDesc formatDesc;

    struct hggcExtent extent;

    unsigned int flags;

    unsigned int numLevels;

    unsigned int reserved[16];
};

enum __device_builtin__ hggcExternalSemaphoreHandleType {

    hggcExternalSemaphoreHandleTypeOpaqueFd       = 1,

    hggcExternalSemaphoreHandleTypeOpaqueWin32    = 2,

    hggcExternalSemaphoreHandleTypeOpaqueWin32Kmt = 3,

    hggcExternalSemaphoreHandleTypeD3D12Fence     = 4,

    hggcExternalSemaphoreHandleTypeD3D11Fence     = 5,

     hggcExternalSemaphoreHandleTypeHgSciSync     = 6,

    hggcExternalSemaphoreHandleTypeKeyedMutex     = 7,

    hggcExternalSemaphoreHandleTypeKeyedMutexKmt  = 8,

    hggcExternalSemaphoreHandleTypeTimelineSemaphoreFd  = 9,

    hggcExternalSemaphoreHandleTypeTimelineSemaphoreWin32  = 10
};

struct __device_builtin__ hggcExternalSemaphoreHandleDesc {

    enum hggcExternalSemaphoreHandleType type;
    union {

        int fd;

        struct {

            void *handle;

            const void *name;
        } win32;

        const void* hgSciSyncObj;
    } handle;

    unsigned int flags;

    unsigned int reserved[16];
};

struct __device_builtin__ hggcExternalSemaphoreSignalParams{
    struct {

        struct {

            unsigned long long value;
        } fence;
        union {

            void *fence;
            unsigned long long reserved;
        } hgSciSync;

        struct {

            unsigned long long key;
        } keyedMutex;
        unsigned int reserved[12];
    } params;

    unsigned int flags;
    unsigned int reserved[16];
};

struct __device_builtin__ hggcExternalSemaphoreWaitParams {
    struct {

        struct {

            unsigned long long value;
        } fence;
        union {

            void *fence;
            unsigned long long reserved;
        } hgSciSync;

        struct {

            unsigned long long key;

            unsigned int timeoutMs;
        } keyedMutex;
        unsigned int reserved[10];
    } params;

    unsigned int flags;
    unsigned int reserved[16];
};

#define RESOURCE_ABI_BYTES 40

enum __device_builtin__ hggcDevSmResourceGroup_flags {
    hggcDevSmResourceGroupDefault         = 0,
    hggcDevSmResourceGroupBackfill        = 0x1 << 0
};

enum __device_builtin__ hggcDevSmResourceSplitByCount_flags {
    hggcDevSmResourceSplitIgnoreSmCoscheduling = 0x1,
    hggcDevSmResourceSplitMaxPotentialClusterSize = 0x2
};

enum __device_builtin__ hggcDevResourceType {
    hggcDevResourceTypeInvalid    = 0,
    hggcDevResourceTypeSm         = 1,
    hggcDevResourceTypeWorkqueueConfig = 1000,
    hggcDevResourceTypeWorkqueue = 10000,
};

struct __device_builtin__ hggcDevSmResource {
    unsigned int smCount;
    unsigned int minSmPartitionSize;
    unsigned int smCoscheduledAlignment;
    unsigned int flags;
};

enum __device_builtin__ hggcDevWorkqueueConfigScope {
    hggcDevWorkqueueConfigScopeDeviceCtx = 0,
    hggcDevWorkqueueConfigScopeGreenCtxBalanced = 1,
};

struct __device_builtin__ hggcDevWorkqueueConfigResource {
    int device;
    unsigned int wqConcurrencyLimit;
    enum hggcDevWorkqueueConfigScope sharingScope;
};

struct __device_builtin__ hggcDevWorkqueueResource {
    unsigned char reserved[RESOURCE_ABI_BYTES];
};

typedef __device_builtin__ struct hggcDevSmResourceGroupParams_st {
    unsigned int smCount;
    unsigned int coscheduledSmCount;
    unsigned int preferredCoscheduledSmCount;
    unsigned int flags;
    unsigned int reserved[12];
} hggcDevSmResourceGroupParams;

typedef __device_builtin__ struct hggcDevResource_st {
    enum hggcDevResourceType type;
    unsigned char _internal_padding[92];
    union {
        struct hggcDevSmResource sm;
        struct hggcDevWorkqueueConfigResource wqConfig;
        struct hggcDevWorkqueueResource wq;
        unsigned char _oversize[RESOURCE_ABI_BYTES];
    };
    struct hggcDevResource_st* nextResource;
} hggcDevResource;

#undef RESOURCE_ABI_BYTES

typedef __device_builtin__ enum hggcError hggcError_t;

typedef __device_builtin__ struct HGstream_st *hggcStream_t;

typedef __device_builtin__ struct HGevent_st *hggcEvent_t;

typedef __device_builtin__ enum hggcOutputMode hggcOutputMode_t;

typedef __device_builtin__ struct hggcGraphicsResource *hggcGraphicsResource_t;

typedef __device_builtin__ struct HGexternalMemory_st *hggcExternalMemory_t;

typedef __device_builtin__ struct HGexternalSemaphore_st *hggcExternalSemaphore_t;

typedef __device_builtin__ struct HGgraph_st *hggcGraph_t;

typedef __device_builtin__ struct HGgraphNode_st *hggcGraphNode_t;

typedef __device_builtin__ struct HGuserObject_st *hggcUserObject_t;

typedef __device_builtin__ unsigned long long hggcGraphConditionalHandle;

typedef __device_builtin__ struct HGfunc_st *hggcFunction_t;

typedef __device_builtin__ struct HGkern_st *hggcKernel_t;

enum __device_builtin__ hggcJitOption
{

    hggcJitMaxRegisters = 0,

    hggcJitThreadsPerBlock = 1,

    hggcJitWallTime = 2,

    hggcJitInfoLogBuffer = 3,

    hggcJitInfoLogBufferSizeBytes = 4,

    hggcJitErrorLogBuffer = 5,

    hggcJitErrorLogBufferSizeBytes = 6,

    hggcJitOptimizationLevel = 7,

    hggcJitFallbackStrategy = 10,

    hggcJitGenerateDebugInfo = 11,

    hggcJitLogVerbose = 12,

    hggcJitGenerateLineInfo = 13,

    hggcJitCacheMode = 14,

    hggcJitPositionIndependentCode = 30,

    hggcJitMinCtaPerSm = 31,

    hggcJitMaxThreadsPerBlock = 32,

    hggcJitOverrideDirectiveValues = 33,
};

enum __device_builtin__ hggcLibraryOption
{
    hggcLibraryHostUniversalFunctionAndDataTable = 0,

    hggcLibraryBinaryIsPreserved = 1,
};

struct __device_builtin__ hggclibraryHostUniversalFunctionAndDataTable
{
    void *functionTable;
    size_t functionWindowSize;
    void *dataTable;
    size_t dataWindowSize;
};

enum __device_builtin__ hggcJit_CacheMode
{
    hggcJitCacheOptionNone = 0,
    hggcJitCacheOptionCG,
    hggcJitCacheOptionCA
};

enum __device_builtin__ hggcJit_Fallback
{
    hggcPreferTix = 0,

    hggcPreferBinary
};

typedef __device_builtin__ struct HGlib_st *hggcLibrary_t;

typedef __device_builtin__ struct HGmemPoolHandle_st *hggcMemPool_t;

enum __device_builtin__ hggcCGScope {
    hggcCGScopeInvalid   = 0,
    hggcCGScopeGrid      = 1,
    hggcCGScopeReserved  = 2
};

struct __device_builtin__ hggcKernelNodeParams {
    void* func;
    dim3 gridDim;
    dim3 blockDim;
    unsigned int sharedMemBytes;
    void **kernelParams;
    void **extra;
};

enum __device_builtin__ hggcKernelFunctionType {
    hggcKernelFunctionTypeUnspecified = 0x00,
    hggcKernelFunctionTypeDeviceEntry = 0x01,
    hggcKernelFunctionTypeKernel      = 0x02,
    hggcKernelFunctionTypeFunction    = 0x03
};

struct __device_builtin__ hggcKernelNodeParamsV2 {
    union {
        void*          func;
        hggcKernel_t   kern;
        hggcFunction_t hgFunc;
    };
    #if !defined(__cplusplus) || __cplusplus >= 201103L
        dim3 gridDim;
        dim3 blockDim;
    #else

        uint3 gridDim;
        uint3 blockDim;
    #endif
    unsigned int sharedMemBytes;
    void **kernelParams;
    void **extra;
    hggcExecutionContext_t ctx;
    enum hggcKernelFunctionType functionType;
};

struct __device_builtin__ hggcExternalSemaphoreSignalNodeParams {
    hggcExternalSemaphore_t* extSemArray;
    const struct hggcExternalSemaphoreSignalParams* paramsArray;
    unsigned int numExtSems;
};

struct __device_builtin__ hggcExternalSemaphoreSignalNodeParamsV2 {
    hggcExternalSemaphore_t* extSemArray;
    const struct hggcExternalSemaphoreSignalParams* paramsArray;
    unsigned int numExtSems;
};

struct __device_builtin__ hggcExternalSemaphoreWaitNodeParams {
    hggcExternalSemaphore_t* extSemArray;
    const struct hggcExternalSemaphoreWaitParams* paramsArray;
    unsigned int numExtSems;
};

struct __device_builtin__ hggcExternalSemaphoreWaitNodeParamsV2 {
    hggcExternalSemaphore_t* extSemArray;
    const struct hggcExternalSemaphoreWaitParams* paramsArray;
    unsigned int numExtSems;
};

enum __device_builtin__ hggcGraphConditionalHandleFlags {
    hggcGraphCondAssignDefault = 1
};

enum __device_builtin__ hggcGraphConditionalNodeType {
    hggcGraphCondTypeIf  = 0,
    hggcGraphCondTypeWhile = 1,
    hggcGraphCondTypeSwitch = 2,
};

struct __device_builtin__ hggcConditionalNodeParams {
    hggcGraphConditionalHandle handle;
    enum hggcGraphConditionalNodeType type;
    unsigned int size;
    hggcGraph_t *phGraph_out;
    hggcExecutionContext_t ctx;
};

enum __device_builtin__ hggcGraphNodeType {
    hggcGraphNodeTypeKernel      = 0x00,
    hggcGraphNodeTypeMemcpy      = 0x01,
    hggcGraphNodeTypeMemset      = 0x02,
    hggcGraphNodeTypeHost        = 0x03,
    hggcGraphNodeTypeGraph       = 0x04,
    hggcGraphNodeTypeEmpty       = 0x05,
    hggcGraphNodeTypeWaitEvent   = 0x06,
    hggcGraphNodeTypeEventRecord = 0x07,
    hggcGraphNodeTypeExtSemaphoreSignal = 0x08,
    hggcGraphNodeTypeExtSemaphoreWait = 0x09,
    hggcGraphNodeTypeMemAlloc    = 0x0a,
    hggcGraphNodeTypeMemFree     = 0x0b,
    hggcGraphNodeTypeConditional = 0x0d,
    hggcGraphNodeTypeReserved16  = 0x10,
    hggcGraphNodeTypeCount
};

enum __device_builtin__ hggcGraphChildGraphNodeOwnership {
    hggcGraphChildGraphOwnershipClone = 0,
    hggcGraphChildGraphOwnershipMove  = 1,
    hggcGraphChildGraphOwnershipInvalid = -1,
};

struct __device_builtin__ hggcChildGraphNodeParams {
    hggcGraph_t graph;
    enum hggcGraphChildGraphNodeOwnership ownership;
};

struct __device_builtin__ hggcEventRecordNodeParams {
    hggcEvent_t event;
};

struct __device_builtin__ hggcEventWaitNodeParams {
    hggcEvent_t event;
};

struct __device_builtin__ hggcGraphNodeParams {
    enum hggcGraphNodeType type;
    int reserved0[3];

    union {
        long long                                      reserved1[29];
        struct hggcKernelNodeParamsV2                  kernel;
        struct hggcMemcpyNodeParams                    memcpy;
        struct hggcMemsetParamsV2                      memset;
        struct hggcHostNodeParamsV2                    host;
        struct hggcChildGraphNodeParams                graph;
        struct hggcEventWaitNodeParams                 eventWait;
        struct hggcEventRecordNodeParams               eventRecord;
        struct hggcExternalSemaphoreSignalNodeParamsV2 extSemSignal;
        struct hggcExternalSemaphoreWaitNodeParamsV2   extSemWait;
        struct hggcMemAllocNodeParamsV2                alloc;
        struct hggcMemFreeNodeParams                   free;
        struct hggcConditionalNodeParams               conditional;
    };

    long long reserved2;
};

typedef __device_builtin__ enum hggcGraphDependencyType_enum {
    hggcGraphDependencyTypeDefault = 0,
    hggcGraphDependencyTypeProgrammatic = 1
} hggcGraphDependencyType;

typedef __device_builtin__ struct hggcGraphEdgeData_st {
    unsigned char from_port;
    unsigned char to_port;
    unsigned char type;
    unsigned char reserved[5];
} hggcGraphEdgeData;

#define hggcGraphKernelNodePortDefault 0

#define hggcGraphKernelNodePortProgrammatic 1

#define hggcGraphKernelNodePortLaunchCompletion 2

typedef struct HGgraphExec_st* hggcGraphExec_t;

enum __device_builtin__ hggcGraphExecUpdateResult {
    hggcGraphExecUpdateSuccess                = 0x0,
    hggcGraphExecUpdateError                  = 0x1,
    hggcGraphExecUpdateErrorTopologyChanged   = 0x2,
    hggcGraphExecUpdateErrorNodeTypeChanged   = 0x3,
    hggcGraphExecUpdateErrorFunctionChanged   = 0x4,
    hggcGraphExecUpdateErrorParametersChanged = 0x5,
    hggcGraphExecUpdateErrorNotSupported      = 0x6,
    hggcGraphExecUpdateErrorUnsupportedFunctionChange = 0x7,
    hggcGraphExecUpdateErrorAttributesChanged = 0x8
};

typedef __device_builtin__ enum hggcGraphInstantiateResult {
    hggcGraphInstantiateSuccess = 0,
    hggcGraphInstantiateError = 1,
    hggcGraphInstantiateInvalidStructure = 2,
    hggcGraphInstantiateNodeOperationNotSupported = 3,
    hggcGraphInstantiateMultipleDevicesNotSupported = 4,
    hggcGraphInstantiateConditionalHandleUnused = 5
} hggcGraphInstantiateResult;

typedef __device_builtin__ struct hggcGraphInstantiateParams_st
{
    unsigned long long flags;
    hggcStream_t uploadStream;
    hggcGraphNode_t errNode_out;
    hggcGraphInstantiateResult result_out;
} hggcGraphInstantiateParams;

typedef __device_builtin__ struct hggcGraphExecUpdateResultInfo_st {

    enum hggcGraphExecUpdateResult result;

    hggcGraphNode_t errorNode;

    hggcGraphNode_t errorFromNode;
} hggcGraphExecUpdateResultInfo;

typedef struct HGgraphDeviceUpdatableNode_st* hggcGraphDeviceNode_t;

enum __device_builtin__ hggcGraphKernelNodeField
{
    hggcGraphKernelNodeFieldInvalid = 0,
    hggcGraphKernelNodeFieldGridDim,
    hggcGraphKernelNodeFieldParam,
    hggcGraphKernelNodeFieldEnabled
};

struct __device_builtin__ hggcGraphKernelNodeUpdate {
    hggcGraphDeviceNode_t node;
    enum hggcGraphKernelNodeField field;
    union {
#if !defined(__cplusplus) || __cplusplus >= 201103L
        dim3 gridDim;
#else

        uint3 gridDim;
#endif
        struct {
            const void *pValue;
            size_t offset;
            size_t size;
        } param;
        unsigned int isEnabled;
    } updateData;
};

enum __device_builtin__ hggcGetDriverEntryPointFlags {
    hggcEnableDefault                = 0x0,
    hggcEnableLegacyStream           = 0x1,
    hggcEnablePerThreadDefaultStream = 0x2
};

enum __device_builtin__ hggcDriverEntryPointQueryResult {
    hggcDriverEntryPointSuccess             = 0,
    hggcDriverEntryPointSymbolNotFound      = 1,
    hggcDriverEntryPointVersionNotSufficent = 2
};

enum __device_builtin__ hggcGraphDebugDotFlags {
    hggcGraphDebugDotFlagsVerbose                  = 1<<0,
    hggcGraphDebugDotFlagsKernelNodeParams         = 1<<2,
    hggcGraphDebugDotFlagsMemcpyNodeParams         = 1<<3,
    hggcGraphDebugDotFlagsMemsetNodeParams         = 1<<4,
    hggcGraphDebugDotFlagsHostNodeParams           = 1<<5,
    hggcGraphDebugDotFlagsEventNodeParams          = 1<<6,
    hggcGraphDebugDotFlagsExtSemasSignalNodeParams = 1<<7,
    hggcGraphDebugDotFlagsExtSemasWaitNodeParams   = 1<<8,
    hggcGraphDebugDotFlagsKernelNodeAttributes     = 1<<9,
    hggcGraphDebugDotFlagsHandles                  = 1<<10
    ,hggcGraphDebugDotFlagsConditionalNodeParams   = 1<<15,
};

enum __device_builtin__ hggcGraphInstantiateFlags {
    hggcGraphInstantiateFlagAutoFreeOnLaunch = 1
  , hggcGraphInstantiateFlagUpload           = 2
  , hggcGraphInstantiateFlagDeviceLaunch     = 4
  , hggcGraphInstantiateFlagUseNodePriority  = 8
};

typedef __device_builtin__ enum hggcLaunchMemSyncDomain {
    hggcLaunchMemSyncDomainDefault = 0,
    hggcLaunchMemSyncDomainRemote  = 1
} hggcLaunchMemSyncDomain;

typedef __device_builtin__ struct hggcLaunchMemSyncDomainMap_st {
    unsigned char default_;
    unsigned char remote;
} hggcLaunchMemSyncDomainMap;

typedef __device_builtin__ enum hggcLaunchAttributePortableClusterMode {
    hggcLaunchPortableClusterModeDefault = 0,
    hggcLaunchPortableClusterModeRequirePortable = 1,
    hggcLaunchPortableClusterModeAllowNonPortable = 2,
} hggcLaunchAttributePortableClusterMode;

typedef __device_builtin__ enum hggcLaunchAttributeID {
    hggcLaunchAttributeIgnore                = 0
  , hggcLaunchAttributeAccessPolicyWindow    = 1
  , hggcLaunchAttributeCooperative           = 2
  , hggcLaunchAttributeSynchronizationPolicy = 3
  , hggcLaunchAttributeClusterDimension                  = 4
  , hggcLaunchAttributeClusterSchedulingPolicyPreference = 5
  , hggcLaunchAttributeProgrammaticStreamSerialization   = 6
  , hggcLaunchAttributeProgrammaticEvent                 = 7
  , hggcLaunchAttributePriority              = 8
  , hggcLaunchAttributeMemSyncDomainMap                  = 9
  , hggcLaunchAttributeMemSyncDomain                    = 10
  , hggcLaunchAttributePreferredClusterDimension = 11
  , hggcLaunchAttributeLaunchCompletionEvent = 12
  , hggcLaunchAttributeDeviceUpdatableKernelNode = 13
  , hggcLaunchAttributePreferredSharedMemoryCarveout = 14
  , hggcLaunchAttributeIcnlinkUtilCentricScheduling  = 16
  , hggcLaunchAttributePortableClusterSizeMode = 17
  , hggcLaunchAttributeSharedMemoryMode = 18
} hggcLaunchAttributeID;

typedef __device_builtin__ union hggcLaunchAttributeValue {
    char pad[64];
    struct hggcAccessPolicyWindow accessPolicyWindow;
    int cooperative;
    enum hggcSynchronizationPolicy syncPolicy;

    struct {
        unsigned int x;
        unsigned int y;
        unsigned int z;
    } clusterDim;
    enum hggcClusterSchedulingPolicy clusterSchedulingPolicyPreference;
    int programmaticStreamSerializationAllowed;

    struct {
        hggcEvent_t event;
        int flags;
        int triggerAtBlockStart;
    } programmaticEvent;
    int priority;
    hggcLaunchMemSyncDomainMap memSyncDomainMap;
    hggcLaunchMemSyncDomain memSyncDomain;

    struct {
        unsigned int x;
        unsigned int y;
        unsigned int z;
    } preferredClusterDim;

    struct {
        hggcEvent_t event;
        int flags;
    } launchCompletionEvent;

    struct {
        int deviceUpdatable;
        hggcGraphDeviceNode_t devNode;
    } deviceUpdatableKernelNode;
    unsigned int sharedMemCarveout;
    unsigned int icnlinkUtilCentricScheduling;
} hggcLaunchAttributeValue;

typedef __device_builtin__ struct hggcLaunchAttribute_st {
    hggcLaunchAttributeID id;
    char pad[8 - sizeof(hggcLaunchAttributeID)];
    hggcLaunchAttributeValue val;
} hggcLaunchAttribute;

typedef __device_builtin__ struct hggcLaunchConfig_st {
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes;
    hggcStream_t stream;
    hggcLaunchAttribute *attrs;
    unsigned int numAttrs;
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
#define hggcKernelNodeAttributePreferredSharedMemoryCarveout hggcLaunchAttributePreferredSharedMemoryCarveout
#define hggcKernelNodeAttributeDeviceUpdatableKernelNode     hggcLaunchAttributeDeviceUpdatableKernelNode
#define hggcKernelNodeAttributeIcnlinkUtilCentricScheduling  hggcLaunchAttributeIcnlinkUtilCentricScheduling

#define hggcKernelNodeAttrValue hggcLaunchAttributeValue

enum __device_builtin__  hggcDeviceNumaConfig {
    hggcDeviceNumaConfigNone  = 0,
    hggcDeviceNumaConfigNumaNode,
};

typedef struct hggcAsyncCallbackEntry* hggcAsyncCallbackHandle_t;

struct hggcAsyncCallbackEntry;

typedef __device_builtin__ enum hggcAsyncNotificationType_enum {
    hggcAsyncNotificationTypeOverBudget = 0x1
} hggcAsyncNotificationType;

typedef __device_builtin__ struct hggcAsyncNotificationInfo
{
    hggcAsyncNotificationType type;
    union {
        struct {
            unsigned long long bytesOverBudget;
        } overBudget;
    } info;
} hggcAsyncNotificationInfo_t;

typedef void (*hggcAsyncCallback)(hggcAsyncNotificationInfo_t*, void*, hggcAsyncCallbackHandle_t);

typedef __device_builtin__ enum HGGClogLevel_enum {
    hggcLogLevelError = 0,
    hggcLogLevelWarning = 1
} hggcLogLevel;

typedef __device_builtin__ struct HGlogsCallbackEntry_st *hggcLogsCallbackHandle;
typedef __device_builtin__ unsigned int hggcLogIterator;

enum __device_builtin__ hggcFabricOpStatusSource {
    hggcFabricOpStatusSourceMbarrierV1 = 0x0,

    hggcFabricOpStatusSourceMax        = 0x7FFFFFFF
};

enum __device_builtin__ hggcFabricOpStatusInfo {
    hggcFabricOpStatusInfoSuccess           = 0x0,
    hggcFabricOpStatusInfoLast              = hggcFabricOpStatusInfoSuccess,

    hggcFabricOpStatusInfoMax               = 0x7FFFFFFF
};

/** @} */
/** @} */

#undef __HGGC_DEPRECATED

#endif