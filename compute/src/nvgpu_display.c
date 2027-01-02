/*
 * nvgpu_display.c
 *
 * Direct RTX 5070 (GB205) NV_DISPLAY (HDMI / DisplayPort) driver via GSP-RM.
 * Targets NVIDIA open-gpu-kernel-modules 620.85.02 RM Display & NvDisplay 5.x ABI.
 */

#include "nvgpu_display.h"
#include "nvgpu_internal.h"
#include "nvgpu_rm.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* RM Display Object Classes (NVIDIA open-gpu-kernel-modules 620.85.02) */
#define NV04_DISPLAY_COMMON               0x00000073U
#define NVC770_DISPLAY                    0x0000C770U /* Ada / fallback */
#define NVC970_DISPLAY                    0x0000C970U /* NvDisplay 5.0 */
#define NVCA70_DISPLAY                    0x0000CA70U /* Blackwell GB205 NvDisplay 5.2 */
#define NVCB70_DISPLAY                    0x0000CB70U
#define NVCC70_DISPLAY                    0x0000CC70U
#define NVCE70_DISPLAY                    0x0000CE70U

/* NV04_DISPLAY_COMMON (0x0073) Control Commands */
#define NV0073_CTRL_CMD_SYSTEM_GET_NUM_HEADS                0x00730102U
#define NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED                0x00730107U
#define NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE            0x00730108U
#define NV0073_CTRL_CMD_SYSTEM_VRR_DISPLAY_INFO             0x0073012CU
#define NV0073_CTRL_CMD_SYSTEM_CLEAR_ELV_BLOCK              0x0073012EU
#define NV0073_CTRL_CMD_SYSTEM_ARM_LIGHTWEIGHT_SUPERVISOR   0x0073012FU
#define NV0073_CTRL_CMD_SYSTEM_CONFIG_VRR_PSTATE_SWITCH     0x00730134U
#define NV0073_CTRL_CMD_SPECIFIC_GET_TYPE                   0x00730240U
#define NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2                0x00730245U
#define NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA         0x00730250U
#define NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET              0x00730288U
#define NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET_CTRL         0x00730289U
#define NV0073_CTRL_CMD_SPECIFIC_OR_GET_INFO                0x0073028BU
#define NV0073_CTRL_CMD_SPECIFIC_SET_HDMI_ENABLE            0x00730273U
#define NV0073_CTRL_CMD_SPECIFIC_SET_HDMI_AUDIO_MUTESTREAM  0x00730275U
#define NV0073_CTRL_CMD_SPECIFIC_SET_HDMI_SINK_CAPS         0x00730293U
#define NV0073_CTRL_CMD_DFP_SET_ELD_AUDIO_CAPS              0x00731144U
#define NV0073_CTRL_CMD_DFP_SET_AUDIO_ENABLE                0x00731150U
#define NV0073_CTRL_CMD_DFP_ASSIGN_SOR                      0x00731152U
#define NV0073_CTRL_CMD_DP_AUXCH_CTRL                       0x00731341U
#define NV0073_CTRL_CMD_DP_CTRL                             0x00731343U
#define NV0073_CTRL_CMD_DP_SET_AUDIO_MUTESTREAM             0x00731359U
#define NV0073_CTRL_CMD_DP_CONFIGURE_STREAM                 0x00731362U
#define NV0073_CTRL_CMD_DP_SET_MANUAL_DISPLAYPORT           0x00731365U
#define NV0073_CTRL_CMD_DP_GET_CAPS                         0x00731369U
#define NV0073_CTRL_CMD_DP_ENABLE_VRR                       0x0073137DU
#define NV0073_CTRL_CMD_DP_SET_MSA_PROPERTIES_V2            0x00731381U

/* Internal GSP-RM display memory & pushbuffer registration commands */
#define NV2080_CTRL_CMD_INTERNAL_DISPLAY_WRITE_INST_MEM     0x20800A49U
#define NV2080_CTRL_CMD_INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER 0x20800A58U

#define NV0073_CTRL_SET_OD_MAX_PACKET_SIZE                  36U
#define NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_DRIVER_BEGIN    3U
#define NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_DRIVER_CHALLENGE 4U
#define NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_DRIVER_CHECK    5U
#define NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_RESET_MONITOR   6U
#define NV0073_CTRL_DP_CMD_ENABLE_VRR_STATUS_PENDING        0x80000001U

/* Display channel geometry & BAR0 register layout */
#define NVGPU_DISP_MAX_HEADS              4U
#define NVGPU_DISP_MAX_WINS               8U
#define NVGPU_DISP_PB_BYTES               16384U
#define NVGPU_DISP_PB_DWORDS              (NVGPU_DISP_PB_BYTES / 4U) /* 4096 */
#define NVGPU_DISP_PB_USABLE_DWORDS       (NVGPU_DISP_PB_DWORDS - 1U)
#define NVGPU_DISP_BAR0_CORE_BASE         0x00680000U
#define NVGPU_DISP_BAR0_WIN_BASE(w)       (0x00690000U + (uint32_t)(w) * 0x1000U)
#define NVGPU_DISP_BAR0_CURSOR_BASE(h)    (0x006D8000U + (uint32_t)(h) * 0x1000U)
#define NVGPU_DISP_BAR0_INFOFRAME(h)      (0x006F0000U + (uint32_t)(h) * 0x0400U)
#define NVGPU_DISP_INST_MEM_BYTES         0x00010000U

/* Shared 16 KB notifier / 64-bit release semaphore layout */
#define NVGPU_DISP_CORE_NOTIF_OFF         0x0000U
#define NVGPU_DISP_WIN_NOTIF_OFF(h)       (0x0100U + (uint32_t)(h) * 0x0040U)
#define NVGPU_DISP_WIN_REL_SEM_OFF(h)     (0x0200U + (uint32_t)(h) * 0x0040U)

/* NvDisplay notifier status bits (NV_DISP_NOTIFIER__0) */
#define NV_DISP_NOTIFIER_STATUS_SHIFT     30U
#define NV_DISP_NOTIFIER_STATUS_FINISHED  2U

/* EVO DMA pushbuffer opcodes */
#define EVO_DMA_SSDM_SUBDEV0              0x60000001U /* (3<<29) | 1 */
#define EVO_DMA_JUMP_TO_ZERO              0x20000000U /* (1<<29) | 0 */
#define EVO_DMA_MTHD_INCR1(mthd)          ((1U << 18) | ((uint32_t)(mthd) & 0xFFFCU))

/* NVCA7D / NVC97D Core channel methods (clca7d.h) */
#define NVCA7D_UPDATE                                   0x0200U
#define NVCA7D_SET_NOTIFIER_CONTROL                     0x020CU
#define NVCA7D_SET_INTERLOCK_FLAGS                      0x0218U
#define NVCA7D_SET_WINDOW_INTERLOCK_FLAGS               0x021CU
#define NVCA7D_SET_SURFACE_ADDRESS_HI_NOTIFIER          0x0260U
#define NVCA7D_SET_SURFACE_ADDRESS_LO_NOTIFIER          0x0264U
#define NVCA7D_SOR_SET_CONTROL(i)                       (0x0300U + (uint32_t)(i) * 0x0020U)
#define NVCA7D_WINDOW_SET_CONTROL(w)                    (0x1000U + (uint32_t)(w) * 0x0080U)
#define NVCA7D_WINDOW_SET_WINDOW_FORMAT_USAGE_BOUNDS(w) (0x1004U + (uint32_t)(w) * 0x0080U)
#define NVCA7D_WINDOW_SET_MAX_INPUT_SCALE_FACTOR(w)     (0x100CU + (uint32_t)(w) * 0x0080U)
#define NVCA7D_WINDOW_SET_WINDOW_USAGE_BOUNDS(w)        (0x1010U + (uint32_t)(w) * 0x0080U)
#define NVCA7D_WINDOW_SET_PHYSICAL(w)                   (0x1014U + (uint32_t)(w) * 0x0080U)
#define NVCA7D_HEAD_SET_PROCAMP(h)                      (0x2000U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_CONTROL_OUTPUT_RESOURCE(h)      (0x2004U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_CONTROL(h)                      (0x2008U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_PIXEL_CLOCK_FREQUENCY(h)        (0x200CU + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_CONTROL_OUTPUT_SCALER(h)        (0x2014U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_DITHER_CONTROL(h)               (0x2018U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_PIXEL_CLOCK_CONFIGURATION(h)    (0x201CU + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_DISPLAY_ID(h, b)                (0x2020U + (uint32_t)(h) * 0x0800U + (uint32_t)(b) * 4U)
#define NVCA7D_HEAD_SET_PIXEL_CLOCK_FREQUENCY_MAX(h)    (0x2028U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_MAX_OUTPUT_SCALE_FACTOR(h)      (0x202CU + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_HEAD_USAGE_BOUNDS(h)            (0x2030U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_STALL_LOCK(h)                   (0x2034U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_LOCK_CHAIN(h)                   (0x2044U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_VIEWPORT_POINT_IN(h)            (0x2048U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_VIEWPORT_SIZE_IN(h)             (0x204CU + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_VIEWPORT_SIZE_OUT(h)            (0x2058U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_VIEWPORT_POINT_OUT_ADJUST(h)    (0x205CU + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_TILE_MASK(h)                    (0x2060U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_RASTER_SIZE(h)                  (0x2064U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_RASTER_SYNC_END(h)              (0x2068U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_RASTER_BLANK_END(h)             (0x206CU + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_RASTER_BLANK_START(h)           (0x2070U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_OVERSCAN_COLOR(h)               (0x2078U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_HDMI_CTRL(h)                    (0x2080U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_CONTROL_CURSOR(h)               (0x209CU + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_PRESENT_CONTROL_CURSOR(h)       (0x20A0U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_PIXEL_CLOCK_FREQUENCY_HI(h)     (0x20C0U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_PIXEL_CLOCK_FREQUENCY_HI_MAX(h) (0x20C4U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_SURFACE_ADDRESS_HI_OLUT(h)      (0x2158U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_SURFACE_ADDRESS_LO_OLUT(h)      (0x215CU + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_SURFACE_ADDRESS_HI_CURSOR(h, b) (0x2170U + (uint32_t)(h) * 0x0800U + (uint32_t)(b) * 4U)
#define NVCA7D_HEAD_SET_SURFACE_ADDRESS_LO_CURSOR(h, b) (0x2178U + (uint32_t)(h) * 0x0800U + (uint32_t)(b) * 4U)
#define NVCA7D_HEAD_SET_DISPLAY_RATE(h)                 (0x21A8U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_MIN_FRAME_IDLE(h)               (0x2218U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_DESKTOP_COLOR_ALPHA_RED(h)      (0x2220U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_DESKTOP_COLOR_GREEN_BLUE(h)     (0x2224U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_OCSC0CONTROL(h)                 (0x2240U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_OCSC1CONTROL(h)                 (0x229CU + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_DSC_CONTROL(h)                  (0x22D4U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_DSC_PPS_CONTROL(h)              (0x22D8U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_INFOFRAME_CTRL(h)               (0x23A4U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_INFOFRAME_HEADER(h)             (0x23A8U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_INFOFRAME_DATA0(h)              (0x23ACU + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_RGB2ITP_CONTROL(h)              (0x2470U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_HEAD_SET_ITP2RGB_CONTROL(h)              (0x2478U + (uint32_t)(h) * 0x0800U)
#define NVCA7D_TILE_SET_TILE_SIZE(t)                    (0x6000U + (uint32_t)(t) * 0x0200U)

/* NVCA7E / NVC97E Window channel methods (clca7e.h) */
#define NVCA7E_UPDATE                                   0x0200U
#define NVCA7E_SET_SEMAPHORE_CONTROL                    0x020CU
#define NVCA7E_SET_SEMAPHORE_RELEASE                    0x0214U
#define NVCA7E_SET_NOTIFIER_CONTROL                     0x0220U
#define NVCA7E_SET_SIZE                                 0x0224U
#define NVCA7E_SET_STORAGE                              0x0228U
#define NVCA7E_SET_PARAMS                               0x022CU
#define NVCA7E_SET_PLANAR_STORAGE(b)                    (0x0230U + (uint32_t)(b) * 4U)
#define NVCA7E_SET_SEMAPHORE_RELEASE_HI                 0x023CU
#define NVCA7E_SET_POINT_IN(b)                          (0x0290U + (uint32_t)(b) * 4U)
#define NVCA7E_SET_SIZE_IN                              0x0298U
#define NVCA7E_SET_SIZE_OUT                             0x02A4U
#define NVCA7E_SET_CONTROL_INPUT_SCALER                 0x02A8U
#define NVCA7E_SET_COMPOSITION_CONTROL                  0x02ECU
#define NVCA7E_SET_PRESENT_CONTROL                      0x0308U
#define NVCA7E_SET_ACQ_SEMAPHORE_VALUE_HI               0x030CU
#define NVCA7E_SET_ACQ_SEMAPHORE_CONTROL                0x0330U
#define NVCA7E_SET_ACQ_SEMAPHORE_VALUE                  0x0334U
#define NVCA7E_SET_SCAN_DIRECTION                       0x033CU
#define NVCA7E_SET_INTERLOCK_FLAGS                      0x0370U
#define NVCA7E_SET_WINDOW_INTERLOCK_FLAGS               0x0374U
#define NVCA7E_SET_FMT_COEFFICIENT_C00                  0x0400U
#define NVCA7E_SET_CSC00CONTROL                         0x045CU
#define NVCA7E_SET_CSC0LUT_CONTROL                      0x04A0U
#define NVCA7E_SET_CSC01CONTROL                         0x04BCU
#define NVCA7E_SET_CSC10CONTROL                         0x053CU
#define NVCA7E_SET_CSC1LUT_CONTROL                      0x0580U
#define NVCA7E_SET_CSC11CONTROL                         0x059CU
#define NVCA7E_SET_SURFACE_ADDRESS_HI_SEMAPHORE         0x0640U
#define NVCA7E_SET_SURFACE_ADDRESS_LO_SEMAPHORE         0x0644U
#define NVCA7E_SET_SURFACE_ADDRESS_HI_ACQ_SEMAPHORE     0x0648U
#define NVCA7E_SET_SURFACE_ADDRESS_LO_ACQ_SEMAPHORE     0x064CU
#define NVCA7E_SET_SURFACE_ADDRESS_HI_NOTIFIER          0x0650U
#define NVCA7E_SET_SURFACE_ADDRESS_LO_NOTIFIER          0x0654U
#define NVCA7E_SET_SURFACE_ADDRESS_HI_ISO(b)            (0x0658U + (uint32_t)(b) * 4U)
#define NVCA7E_SET_SURFACE_ADDRESS_LO_ISO(b)            (0x0670U + (uint32_t)(b) * 4U)
#define NVCA7E_SET_SURFACE_ADDRESS_HI_ILUT              0x0688U
#define NVCA7E_SET_SURFACE_ADDRESS_LO_ILUT              0x068CU
#define NVCA7E_SET_SURFACE_ADDRESS_HI_TMO_LUT           0x0690U
#define NVCA7E_SET_SURFACE_ADDRESS_LO_TMO_LUT           0x0694U

/* NVCA7E_SET_PARAMS_FORMAT_* */
#define NVCA7E_FMT_A8R8G8B8                             0x000000CFU
#define NVCA7E_FMT_A8B8G8R8                             0x000000D5U
#define NVCA7E_FMT_A2B10G10R10                          0x000000D1U
#define NVCA7E_FMT_RF16_GF16_BF16_AF16                  0x000000CAU

/* Exact 620.85.02 Wire Structs */
typedef struct Nv0073NumHeadsParams {
    uint32_t subDeviceInstance;
    uint32_t flags;
    uint32_t numHeads;
} Nv0073NumHeadsParams;

typedef struct Nv0073SupportedParams {
    uint32_t subDeviceInstance;
    uint32_t displayMask;
    uint32_t displayMaskDDC;
} Nv0073SupportedParams;

typedef struct Nv0073ConnectStateParams {
    uint32_t subDeviceInstance;
    uint32_t flags;
    uint32_t displayMask;
    uint32_t retryTimeMs;
} Nv0073ConnectStateParams;

typedef struct Nv0073GetTypeParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t displayType;
} Nv0073GetTypeParams;

typedef struct Nv0073GetEdidV2Params {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t bufferSize;
    uint32_t flags;
    uint8_t  edidBuffer[2048];
} Nv0073GetEdidV2Params;

typedef struct Nv0073ConnectorDataItem {
    uint32_t index;
    uint32_t type;
    uint32_t location;
} Nv0073ConnectorDataItem;

typedef struct Nv0073GetConnectorDataParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t flags;
    uint32_t DDCPartners;
    uint32_t count;
    Nv0073ConnectorDataItem data[4];
    uint32_t platform;
} Nv0073GetConnectorDataParams;

typedef struct Nv0073OrGetInfoParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t index;
    uint32_t type;              /* 2 = SOR */
    uint32_t protocol;          /* 1=TMDS_A, 2=TMDS_B, 5=DUAL_TMDS, 8=DP_A, 9=DP_B */
    uint32_t ditherType;
    uint32_t ditherAlgo;
    uint32_t location;
    uint32_t rootPortId;
    uint32_t dcbIndex;
    uint64_t vbiosAddress;
    uint8_t  bIsLitByVbios;
    uint8_t  bIsDispDynamic;
    uint8_t  pad[6];
} Nv0073OrGetInfoParams;
_Static_assert(sizeof(Nv0073OrGetInfoParams) == 56U, "0x0073028B ABI");

typedef struct Nv0073DfpAssignSorParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint8_t  sorExcludeMask;
    uint8_t  pad0[3];
    uint32_t slaveDisplayId;
    uint32_t forceSublinkConfig;
    uint8_t  bIs2Head1Or;
    uint8_t  pad1[3];
    uint32_t sorAssignList[4];
    struct {
        uint32_t displayMask;
        uint32_t sorType;
    } sorAssignListWithTag[4];
    uint8_t  reservedSorMask;
    uint8_t  pad2[3];
    uint32_t flags;
} Nv0073DfpAssignSorParams;
_Static_assert(sizeof(Nv0073DfpAssignSorParams) == 80U, "0x00731152 ABI");

typedef struct Nv0073ClearElvBlockParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
} Nv0073ClearElvBlockParams;
_Static_assert(sizeof(Nv0073ClearElvBlockParams) == 8U, "0x0073012E ABI");

typedef struct Nv0073ArmLwsvParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint8_t  bArmLWSV;
    uint8_t  bVrrState;
    uint8_t  pad[2];
    uint32_t vActive;
    uint32_t vfp;
} Nv0073ArmLwsvParams;
_Static_assert(sizeof(Nv0073ArmLwsvParams) == 20U, "0x0073012F ABI");

typedef struct Nv2080InternalDispChanPushbufferParams {
    uint32_t addressSpace;      /* 1 = ADDR_SYSMEM */
    uint32_t _pad0;
    uint64_t physicalAddr;      /* 16 KB aligned DART IOVA */
    uint64_t limit;             /* 0x3FFF (16384 - 1) */
    uint32_t cacheSnoop;        /* 1 */
    uint32_t hclass;            /* 0xCA7D or 0xCA7E */
    uint32_t channelInstance;   /* 0 for Core, head*2 for Window */
    uint8_t  valid;             /* 1 */
    uint8_t  _pad1[3];
    uint32_t pbTargetAperture;  /* 3 = PHYS_PCI_COHERENT */
    uint32_t channelPBSize;     /* 2 = PB_SIZE_16KB */
    uint32_t subDeviceId;       /* 1 (SSDM bit 0) */
    uint32_t _pad2;
} Nv2080InternalDispChanPushbufferParams;
_Static_assert(sizeof(Nv2080InternalDispChanPushbufferParams) == 56U, "0x20800A58 ABI");

typedef struct Nv50VaioChannelDmaAllocParams {
    uint32_t channelInstance;
    uint32_t hObjectBuffer;     /* non-zero synthetic handle: 0xD1500001U + idx */
    uint32_t hObjectNotify;     /* 0 */
    uint32_t offset;            /* 0 */
    uint64_t pControl;          /* 0 */
    uint32_t flags;             /* 0 = CONNECT_PB_AT_GRAB_YES */
    uint32_t channelPBSize;     /* 2 = PB_SIZE_16KB */
    uint32_t subDeviceId;       /* 1 */
    uint32_t _pad;
} Nv50VaioChannelDmaAllocParams;
_Static_assert(sizeof(Nv50VaioChannelDmaAllocParams) == 40U, "NV50VAIO alloc ABI");

typedef struct Nv0073VrrDisplayInfoParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint8_t  bAddition;
    uint8_t  pad[3];
} Nv0073VrrDisplayInfoParams;

typedef struct Nv0073ConfigVrrPstateSwitchParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint8_t  bVrrState;
    uint8_t  bVrrDirty;
    uint8_t  bVrrEnabled;
    uint8_t  pad;
    uint32_t maxVblankExtension;
    uint32_t internalVRRHeadVblankStretch;
    uint32_t minVblankExtension;
} Nv0073ConfigVrrPstateSwitchParams;

typedef struct Nv0073DpEnableVrrParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t cmd;
    uint32_t result;
} Nv0073DpEnableVrrParams;

typedef struct Nv0073DpMsaMask {
    uint8_t miscMask[2];
    uint8_t bRasterTotalHorizontal;
    uint8_t bRasterTotalVertical;
    uint8_t bActiveStartHorizontal;
    uint8_t bActiveStartVertical;
    uint8_t bSurfaceTotalHorizontal;
    uint8_t bSurfaceTotalVertical;
    uint8_t bSyncWidthHorizontal;
    uint8_t bSyncPolarityHorizontal;
    uint8_t bSyncHeightVertical;
    uint8_t bSyncPolarityVertical;
    uint8_t bReservedEnable[3];
} Nv0073DpMsaMask;

typedef struct Nv0073DpMsaValues {
    uint8_t  misc[2];
    uint16_t rasterTotalHorizontal;
    uint16_t rasterTotalVertical;
    uint16_t activeStartHorizontal;
    uint16_t activeStartVertical;
    uint16_t surfaceTotalHorizontal;
    uint16_t surfaceTotalVertical;
    uint16_t syncWidthHorizontal;
    uint16_t syncPolarityHorizontal;
    uint16_t syncHeightVertical;
    uint16_t syncPolarityVertical;
    uint8_t  reserved[3];
} Nv0073DpMsaValues;

typedef struct Nv0073DpSetMsaV2Params {
    uint32_t          subDeviceInstance;
    uint32_t          displayId;
    uint8_t           bEnableMSA;
    uint8_t           bStereoPhaseInverse;
    uint8_t           bCacheMsaOverrideForNextModeset;
    uint8_t           pad;
    Nv0073DpMsaMask   featureMask;
    Nv0073DpMsaValues featureValues;
    uint8_t           bDebugValues;
    uint8_t           pad2;
    Nv0073DpMsaValues featureDebugValues;
} Nv0073DpSetMsaV2Params;

typedef struct Nv0073SetOdPacketParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t transmitControl;
    uint32_t packetSize;
    uint32_t targetHead;
    uint8_t  bUsePsrHeadforSdp;
    uint8_t  aPacket[NV0073_CTRL_SET_OD_MAX_PACKET_SIZE];
    uint8_t  pad[3];
} Nv0073SetOdPacketParams;

typedef struct Nv0073SetOdPacketCtrlParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t type;
    uint32_t transmitControl;
} Nv0073SetOdPacketCtrlParams;

typedef struct Nv2080InternalDispWriteInstMemParams {
    uint64_t instMemPhysAddr;
    uint64_t instMemSize;
    uint32_t instMemAddrSpace;    /* 2 = ADDR_FBMEM */
    uint32_t instMemCpuCacheAttr; /* 2 = WC */
} Nv2080InternalDispWriteInstMemParams;
_Static_assert(sizeof(Nv2080InternalDispWriteInstMemParams) == 24U, "0x20800A49 ABI");

typedef struct Nv50VaioChannelPioAllocParams {
    uint32_t channelInstance;
    uint32_t hObjectNotify;
    uint64_t pControl;
} Nv50VaioChannelPioAllocParams;
_Static_assert(sizeof(Nv50VaioChannelPioAllocParams) == 16U, "NVCA7A PIO alloc ABI");

typedef struct Nv0073SetHdmiEnableParams {
    uint8_t  subDeviceInstance;
    uint8_t  pad0[3];
    uint32_t displayId;
    uint8_t  enable;
    uint8_t  pad1[3];
} Nv0073SetHdmiEnableParams;
_Static_assert(sizeof(Nv0073SetHdmiEnableParams) == 12U, "0x00730273 ABI");

typedef struct Nv0073HdmiAudioMuteParams {
    uint8_t  subDeviceInstance;
    uint8_t  pad0[3];
    uint32_t displayId;
    uint8_t  mute;
    uint8_t  pad1[3];
} Nv0073HdmiAudioMuteParams;
_Static_assert(sizeof(Nv0073HdmiAudioMuteParams) == 12U, "0x00730275 ABI");

typedef struct Nv0073SetHdmiSinkCapsParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t caps;
} Nv0073SetHdmiSinkCapsParams;

typedef struct Nv0073SetEldAudioCapsParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t numELDSize;
    uint8_t  bufferELD[96];
    uint32_t maxFreqSupported;
    uint32_t ctrl;
    uint32_t deviceEntry;
} Nv0073SetEldAudioCapsParams;
_Static_assert(sizeof(Nv0073SetEldAudioCapsParams) == 120U, "0x00731144 ABI");

typedef struct Nv0073DfpSetAudioEnableParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint8_t  enable;
    uint8_t  pad[3];
} Nv0073DfpSetAudioEnableParams;
_Static_assert(sizeof(Nv0073DfpSetAudioEnableParams) == 12U, "0x00731150 ABI");

typedef struct Nv0073DpAuxChCtrlParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint8_t  bAddrOnly;
    uint8_t  pad[3];
    uint32_t cmd;
    uint32_t addr;
    uint8_t  data[16];
    uint32_t size;
    uint32_t replyType;
    uint32_t retryTimeMs;
} Nv0073DpAuxChCtrlParams;
_Static_assert(sizeof(Nv0073DpAuxChCtrlParams) == 48U, "0x00731341 ABI");

typedef struct Nv0073DpCtrlParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t cmd;
    uint32_t data;
    uint32_t err;
    uint32_t retryTimeMs;
    uint32_t eightLaneDpcdBaseAddr;
} Nv0073DpCtrlParams;

typedef struct Nv0073DpSetAudioMuteParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t mute;
} Nv0073DpSetAudioMuteParams;

typedef struct Nv0073DpSetManualParams {
    uint32_t subDeviceInstance;
} Nv0073DpSetManualParams;

typedef struct Nv0073DpGetCapsParams {
    uint32_t subDeviceInstance;
    uint32_t sorIndex;
    uint32_t maxLinkRate;
    uint32_t dpVersionsSupported;
    uint32_t UHBRSupported;
    uint32_t minPClkForCompressed;
    uint8_t  bIsMultistreamSupported;
    uint8_t  bIsSCEnabled;
    uint8_t  bHasIncreasedWatermarkLimits;
    uint8_t  bIsPC2Disabled;
    uint8_t  isSingleHeadMSTSupported;
    uint8_t  bFECSupported;
    uint8_t  bIsTrainPhyRepeater;
    uint8_t  bOverrideLinkBw;
    uint8_t  bUseRgFlushSequence;
    uint8_t  bSupportDPDownSpread;
    uint8_t  pad0[2];
    uint8_t  bDPDSC;
    uint8_t  pad1[3];
    uint32_t dscCaps[6];
} Nv0073DpGetCapsParams;
_Static_assert(sizeof(Nv0073DpGetCapsParams) == 64U, "0x00731369 ABI");

typedef struct Nv0073DpConfigureStreamParams {
    uint32_t subDeviceInstance;
    uint32_t head;
    uint32_t sorIndex;
    uint32_t dpLink;
    uint8_t  bEnableOverride;
    uint8_t  bMST;
    uint8_t  pad0[2];
    uint32_t singleHeadMultistreamMode;
    uint32_t hBlankSym;
    uint32_t vBlankSym;
    uint32_t colorFormat;
    uint8_t  bEnableTwoHeadOneOr;
    uint8_t  pad1[3];
    struct {
        uint32_t slotStart;
        uint32_t slotEnd;
        uint32_t PBN;
        uint32_t Timeslice;
        uint32_t sendACT;
        uint32_t singleHeadMSTPipeline;
        uint32_t bEnableAudioOverRightPanel;
    } mst;
    uint8_t  bEnhancedFraming;
    uint8_t  pad2[3];
    uint32_t tuSize;
    uint32_t waterMark;
    uint32_t bEnableAudioOverRightPanel;
} Nv0073DpConfigureStreamParams;
_Static_assert(sizeof(Nv0073DpConfigureStreamParams) == 84U, "0x00731362 ABI");

typedef struct NVGPUDispHeadState {
    bool             active;
    bool             first_flip_done;
    bool             vrr_enabled;
    bool             hdmi_vtem_active;
    bool             dp_link_active;
    bool             audio_active;
    bool             audio_on_dp;
    uint8_t          dp_link_rate;
    uint8_t          dp_link_lanes;
    uint32_t         display_id;
    uint32_t         mode_index;
    uint32_t         or_index;
    uint32_t         or_protocol;
    uint32_t         vfp;
    uint32_t         vrr_min_hz;
    uint32_t         h_win_chan;
    uint32_t         h_cursor_chan;
    uint64_t         cursor_vram_pa;
    NVGPUDMABuffer   win_pb;
    uint32_t         win_put_dw;
    uint64_t         submitted_flip_seq;
    NVGPUDisplayMode mode;
} NVGPUDispHeadState;

struct NVGPUDisplay {
    NVGPUContext       *ctx;
    uint32_t            h_disp_common;
    uint32_t            h_disp;
    uint32_t            h_core_chan;
    uint32_t            h_win_chan; /* alias of heads[0].h_win_chan for compat */
    uint64_t            inst_vram_pa;
    bool                more_watermark;
    bool                uefi_sors_cleared;
    NVGPUDMABuffer      core_pb;
    uint32_t            core_put_dw;
    NVGPUDMABuffer      notif_dma;
    bool                notif_ready;
    NVGPUDispHeadState  heads[NVGPU_DISP_MAX_HEADS];
    NVGPUDisplayInfo    info;
#ifdef NVGPU_DISP_MOCK
    uint8_t            *mock_bar0;
    void              (*mock_kickoff_cb)(NVGPUDisplay *disp, bool is_core,
                                         uint32_t head, const uint32_t *pb,
                                         uint32_t start_dw, uint32_t end_dw);
#endif
};

static uint64_t disp_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void disp_sleep_us(uint32_t us) {
    struct timespec ts = { .tv_sec = 0, .tv_nsec = (long)us * 1000L };
    nanosleep(&ts, NULL);
}

#ifdef NVGPU_DISP_MOCK
static uint64_t g_mock_iova_next = 0x10000000ULL;

static int disp_alloc_dma_page(NVGPUDisplay *disp, NVGPUDMABuffer *buf) {
    (void)disp;
    memset(buf, 0, sizeof(*buf));
    void *ptr = NULL;
    if (posix_memalign(&ptr, NVGPU_DISP_PB_BYTES, NVGPU_DISP_PB_BYTES) != 0 || !ptr)
        return -ENOMEM;
    memset(ptr, 0, NVGPU_DISP_PB_BYTES);
    buf->mapped_ptr = ptr;
    buf->mapped_size = NVGPU_DISP_PB_BYTES;
    buf->info.size = NVGPU_DISP_PB_BYTES;
    buf->info.num_segments = 1;
    buf->segments = (NVGPUDMASegment *)calloc(1, sizeof(NVGPUDMASegment));
    if (!buf->segments) {
        free(ptr);
        memset(buf, 0, sizeof(*buf));
        return -ENOMEM;
    }
    buf->segments[0].iova = g_mock_iova_next;
    buf->segments[0].length = NVGPU_DISP_PB_BYTES;
    g_mock_iova_next += NVGPU_DISP_PB_BYTES;
    return 0;
}

static void disp_free_dma_page(NVGPUDisplay *disp, NVGPUDMABuffer *buf) {
    (void)disp;
    if (buf->mapped_ptr) free(buf->mapped_ptr);
    if (buf->segments) free(buf->segments);
    memset(buf, 0, sizeof(*buf));
}

static int disp_rm_internal_ctrl(NVGPUDisplay *disp, uint32_t cmd,
                                 void *params, uint32_t size, uint32_t *st) {
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    return nvgpu_rm_ctrl(rm, 0xFFFF0001U, cmd, params, size, st);
}

static volatile uint8_t *disp_bar0_base(NVGPUDisplay *disp) {
    return (volatile uint8_t *)disp->mock_bar0;
}
#else
static int disp_alloc_dma_page(NVGPUDisplay *disp, NVGPUDMABuffer *buf) {
    memset(buf, 0, sizeof(*buf));
    NVGPUClient *c = disp->ctx ? nvgpu_ctx_get_client(disp->ctx) : NULL;
    if (!c) return -ENODEV;
    if (nvgpu_dma_alloc(c, NVGPU_DISP_PB_BYTES, 0, true, buf) != 0)
        return -ENOMEM;
    if (!buf->mapped_ptr || buf->info.num_segments == 0 || !buf->segments || !buf->segments[0].iova) {
        nvgpu_dma_free(c, buf);
        memset(buf, 0, sizeof(*buf));
        return -EIO;
    }
    memset(buf->mapped_ptr, 0, NVGPU_DISP_PB_BYTES);
    __sync_synchronize();
    return 0;
}

static void disp_free_dma_page(NVGPUDisplay *disp, NVGPUDMABuffer *buf) {
    if (!buf->mapped_ptr && !buf->info.size) return;
    NVGPUClient *c = disp->ctx ? nvgpu_ctx_get_client(disp->ctx) : NULL;
    if (c) nvgpu_dma_free(c, buf);
    memset(buf, 0, sizeof(*buf));
}

static int disp_rm_internal_ctrl(NVGPUDisplay *disp, uint32_t cmd,
                                 void *params, uint32_t size, uint32_t *st) {
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    NVGPUGsp *gsp = nvgpu_ctx_get_gsp(disp->ctx);
    if (!rm || !gsp || !gsp->static_info.internal_client_handle ||
        !gsp->static_info.internal_subdevice_handle)
        return -ENODEV;
    return nvgpu_rm_ctrl_for(rm,
                             gsp->static_info.internal_client_handle,
                             gsp->static_info.internal_subdevice_handle,
                             cmd, params, size, st);
}

static volatile uint8_t *disp_bar0_base(NVGPUDisplay *disp) {
    NVGPUGsp *gsp = disp->ctx ? nvgpu_ctx_get_gsp(disp->ctx) : NULL;
    return gsp ? gsp->bar0 : NULL;
}
#endif

static uint32_t disp_bar0_rd32(NVGPUDisplay *disp, uint32_t off) {
    volatile uint8_t *bar0 = disp_bar0_base(disp);
    if (!bar0) return 0;
    uint32_t v = *(volatile const uint32_t *)(bar0 + off);
    __sync_synchronize();
    return v;
}

static void disp_bar0_wr32(NVGPUDisplay *disp, uint32_t off, uint32_t val) {
    volatile uint8_t *bar0 = disp_bar0_base(disp);
    if (!bar0) return;
    __sync_synchronize();
    *(volatile uint32_t *)(bar0 + off) = val;
    __sync_synchronize();
}

static uint32_t disp_next_handle(NVGPURm *rm) {
    return rm->next_handle++;
}

static bool edid_block_valid(const uint8_t *block) {
    unsigned sum = 0;
    for (size_t i = 0; i < 128; i++) sum += block[i];
    return (sum & 255U) == 0;
}

static void edid_append_dtd_mode(NVGPUDisplayOutput *out, const uint8_t *dtd) {
    uint32_t pclk_10khz = (uint32_t)dtd[0] | ((uint32_t)dtd[1] << 8);
    if (pclk_10khz == 0 || (dtd[17] & 0x80U)) return; /* non-timing or interlaced */

    uint32_t h_active = (uint32_t)dtd[2] | (((uint32_t)(dtd[4] >> 4)) << 8);
    uint32_t h_blank  = (uint32_t)dtd[3] | (((uint32_t)(dtd[4] & 0xFU)) << 8);
    uint32_t v_active = (uint32_t)dtd[5] | (((uint32_t)(dtd[7] >> 4)) << 8);
    uint32_t v_blank  = (uint32_t)dtd[6] | (((uint32_t)(dtd[7] & 0xFU)) << 8);
    if (!h_active || !v_active) return;

    uint32_t h_sync_off = (uint32_t)dtd[8] | (((uint32_t)((dtd[11] >> 6) & 0x3U)) << 8);
    uint32_t h_sync_w   = (uint32_t)dtd[9] | (((uint32_t)((dtd[11] >> 4) & 0x3U)) << 8);
    uint32_t v_sync_off = (uint32_t)(dtd[10] >> 4) | (((uint32_t)((dtd[11] >> 2) & 0x3U)) << 4);
    uint32_t v_sync_w   = (uint32_t)(dtd[10] & 0xFU) | (((uint32_t)(dtd[11] & 0x3U)) << 4);
    uint8_t  h_sync_neg = 0, v_sync_neg = 0;
    if ((dtd[17] & 0x18U) == 0x18U) {
        h_sync_neg = (dtd[17] & 0x02U) ? 0U : 1U;
        v_sync_neg = (dtd[17] & 0x04U) ? 0U : 1U;
    }

    uint64_t total_px = (uint64_t)(h_active + h_blank) * (uint64_t)(v_active + v_blank);
    if (!total_px) return;
    uint64_t pclk_hz = (uint64_t)pclk_10khz * 10000ULL;
    uint32_t refresh_mhz = (uint32_t)((pclk_hz * 1000ULL + total_px / 2ULL) / total_px);

    if (!out->pref_width) {
        out->pref_width = h_active;
        out->pref_height = v_active;
        out->pref_refresh_hz = (refresh_mhz + 500U) / 1000U;
    }

    for (uint32_t i = 0; i < out->num_modes; i++) {
        if (out->modes[i].width == h_active &&
            out->modes[i].height == v_active &&
            out->modes[i].refresh_mhz == refresh_mhz)
            return;
    }
    if (out->num_modes >= NVGPU_DISP_MAX_MODES) return;

    NVGPUDisplayMode *m = &out->modes[out->num_modes++];
    memset(m, 0, sizeof(*m));
    m->width          = h_active;
    m->height         = v_active;
    m->refresh_mhz    = refresh_mhz;
    m->pixel_clock_hz = pclk_hz;
    m->h_blank        = (uint16_t)h_blank;
    m->h_sync_offset  = (uint16_t)h_sync_off;
    m->h_sync_width   = (uint16_t)h_sync_w;
    m->v_blank        = (uint16_t)v_blank;
    m->v_sync_offset  = (uint16_t)v_sync_off;
    m->v_sync_width   = (uint16_t)v_sync_w;
    m->h_sync_neg     = h_sync_neg;
    m->v_sync_neg     = v_sync_neg;
}

static void parse_edid_preferred_timing(NVGPUDisplayOutput *out) {
    static const uint8_t header[8] = { 0, 255, 255, 255, 255, 255, 255, 0 };
    out->pref_width = 0;
    out->pref_height = 0;
    out->pref_refresh_hz = 0;
    out->vrr_capable = false;
    out->vrr_min_hz = 0;
    out->vrr_max_hz = 0;
    out->dp_adaptive_sync = false;
    out->hdr10_supported = false;
    out->hdr_max_lum_nits = 0;
    out->hdr_min_lum_nits = 0;
    out->is_hdmi_sink = false;
    out->audio_supported = false;
    out->audio_pcm_rates = 0;
    out->audio_pcm_bits = 0;
    out->audio_speakers = 0;
    out->edid_mfg_id = 0;
    out->edid_product_id = 0;
    out->edid_serial = 0;
    out->width_mm = 0;
    out->height_mm = 0;
    memset(out->monitor_name, 0, sizeof(out->monitor_name));
    out->num_modes = 0;

    out->edid_valid = out->edid_size >= 128 &&
                      !memcmp(out->edid, header, sizeof(header)) &&
                      edid_block_valid(out->edid);
    if (!out->edid_valid) return;

    out->edid_mfg_id     = (uint16_t)(((uint16_t)out->edid[8] << 8) | out->edid[9]);
    out->edid_product_id = (uint16_t)((uint16_t)out->edid[10] | ((uint16_t)out->edid[11] << 8));
    out->edid_serial     = (uint32_t)out->edid[12] | ((uint32_t)out->edid[13] << 8) |
                           ((uint32_t)out->edid[14] << 16) | ((uint32_t)out->edid[15] << 24);
    out->width_mm        = (uint16_t)out->edid[21] * 10U;
    out->height_mm       = (uint16_t)out->edid[22] * 10U;

    const bool is_dp = (out->connector_type == 0x45U || out->connector_type == 0x46U || out->connector_type == 0x48U);
    const bool continuous_freq = (out->edid[24] & 0x01U) != 0;

    /* Base block 18-byte descriptors at 54, 72, 90, 108 */
    for (uint32_t off = 54; off <= 108; off += 18) {
        const uint8_t *dtd = out->edid + off;
        if (dtd[0] == 0 && dtd[1] == 0 && dtd[2] == 0 && dtd[3] == 0xFDU) {
            /* Generic vertical range limits do NOT prove VRR.
             * Only enable DP Adaptive-Sync on DP connectors with EDID 1.4
             * continuous-frequency bit set. */
            if (is_dp && continuous_freq) {
                uint32_t v_min = dtd[5];
                uint32_t v_max = (uint32_t)dtd[6] + ((dtd[4] & 0x02U) ? 255U : 0U);
                if (v_min > 0 && v_max > v_min) {
                    out->vrr_capable = true;
                    out->dp_adaptive_sync = true;
                    out->vrr_min_hz = v_min;
                    out->vrr_max_hz = v_max;
                }
            }
        } else if (dtd[0] == 0 && dtd[1] == 0 && dtd[2] == 0 && dtd[3] == 0xFCU) {
            /* Monitor Product Name (up to 13 ASCII characters, padded with 0x0A/0x20) */
            size_t n = 0;
            for (size_t k = 5; k < 18 && n + 1 < sizeof(out->monitor_name); k++) {
                uint8_t ch = dtd[k];
                if (ch == 0x0AU || ch == 0x00U) break;
                if (ch >= 0x20U && ch <= 0x7EU) out->monitor_name[n++] = (char)ch;
            }
            while (n > 0 && out->monitor_name[n - 1] == ' ') out->monitor_name[--n] = '\0';
        } else {
            edid_append_dtd_mode(out, dtd);
        }
    }

    /* CTA-861 extension blocks: Audio SADs, HDMI VSDB, HDR10 Static Metadata, HDMI Forum VRR, extra DTDs */
    for (uint32_t i = 1; i <= out->edid[126] && (i + 1) * 128 <= out->edid_size; i++) {
        const uint8_t *ext = out->edid + i * 128;
        if (ext[0] != 0x02 || !edid_block_valid(ext)) continue;
        if (ext[3] & 0x40U) {
            /* Basic Audio support implies 2ch LPCM 32/44.1/48 kHz 16-bit */
            out->audio_supported = true;
            out->audio_pcm_rates |= 0x07U;
            out->audio_pcm_bits  |= 0x01U;
        }
        uint32_t dtd_off = ext[2];
        if (dtd_off > 4 && dtd_off <= 127) {
            uint32_t pos = 4;
            while (pos < dtd_off) {
                uint8_t hdr = ext[pos];
                uint8_t tag = (hdr >> 5) & 0x07U;
                uint8_t len = hdr & 0x1FU;
                if (pos + 1 + len > dtd_off) break;
                const uint8_t *db = ext + pos + 1;
                if (tag == 1) {
                    /* Audio Data Block: 3-byte Short Audio Descriptors */
                    for (uint8_t a = 0; a + 3 <= len; a += 3) {
                        uint8_t fmt_code = (db[a] >> 3) & 0x0FU;
                        if (fmt_code == 1U) { /* Linear PCM */
                            out->audio_supported = true;
                            out->audio_pcm_rates |= (uint8_t)(db[a + 1] & 0x7FU);
                            out->audio_pcm_bits  |= (uint8_t)(db[a + 2] & 0x07U);
                        }
                    }
                } else if (tag == 4 && len >= 1) {
                    /* Speaker Allocation Data Block */
                    out->audio_speakers = db[0];
                } else if (tag == 3 && len >= 3 &&
                           db[0] == 0x03U && db[1] == 0x0CU && db[2] == 0x00U) {
                    /* HDMI Licensing LLC VSDB (OUI 00-0C-03) */
                    out->is_hdmi_sink = true;
                } else if (tag == 7 && len >= 3 && db[0] == 0x06U) {
                    /* HDR Static Metadata Data Block: byte 1 = supported EOTF mask (bit 2 = ST2084 PQ) */
                    if ((db[1] & (1U << 2)) && (db[2] & 1U)) {
                        out->hdr10_supported = true;
                        if (len >= 4 && db[3]) {
                            double lum = 50.0 * exp2((double)db[3] / 32.0);
                            out->hdr_max_lum_nits = (uint32_t)(lum + 0.5);
                            if (len >= 6 && db[5]) {
                                double fraction = db[5] / 255.0;
                                out->hdr_min_lum_nits =
                                    (uint32_t)(lum * fraction * fraction / 100.0 + 0.5);
                            }
                        }
                    }
                } else if (tag == 3 && len >= 10 &&
                           db[0] == 0xD8U && db[1] == 0x5DU && db[2] == 0xC4U) {
                    /* HDMI Forum Vendor Specific Data Block (OUI C4-5D-D8): VRRmin/VRRmax */
                    uint32_t vrr_min = db[8] & 0x3FU;
                    uint32_t vrr_max = ((uint32_t)(db[8] & 0xC0U) << 2) | (uint32_t)db[9];
                    if (vrr_max > vrr_min && vrr_min > 0) {
                        out->vrr_capable = true;
                        out->dp_adaptive_sync = false;
                        out->vrr_min_hz  = vrr_min;
                        out->vrr_max_hz  = vrr_max;
                    }
                }
                pos += 1 + len;
            }
            for (uint32_t off = dtd_off; off + 18U <= 127U; off += 18U) {
                edid_append_dtd_mode(out, ext + off);
            }
        }
    }
}

static NVGPUDisplayOutput *find_connected_output_mut(NVGPUDisplay *disp, uint32_t id) {
    for (uint32_t i = 0; i < disp->info.num_outputs; ++i) {
        NVGPUDisplayOutput *out = &disp->info.outputs[i];
        if (out->connected && out->display_id == id) return out;
    }
    return NULL;
}

static const NVGPUDisplayOutput *connected_output(const NVGPUDisplay *disp, uint32_t id) {
    for (uint32_t i = 0; i < disp->info.num_outputs; ++i) {
        const NVGPUDisplayOutput *out = &disp->info.outputs[i];
        if (out->connected && out->display_id == id) return out;
    }
    return NULL;
}

static int find_head_for_display(const NVGPUDisplay *disp, uint32_t display_id) {
    for (uint32_t h = 0; h < NVGPU_DISP_MAX_HEADS; h++) {
        if (disp->heads[h].active && disp->heads[h].display_id == display_id)
            return (int)h;
    }
    return -1;
}

static int pick_head_for_display(const NVGPUDisplay *disp, uint32_t display_id) {
    int existing = find_head_for_display(disp, display_id);
    if (existing >= 0) return existing;
    uint32_t max_h = disp->info.num_heads ? disp->info.num_heads : 1U;
    if (max_h > NVGPU_DISP_MAX_HEADS) max_h = NVGPU_DISP_MAX_HEADS;
    for (uint32_t h = 0; h < max_h; h++) {
        if (!disp->heads[h].active) return (int)h;
    }
    return -ENOSPC;
}

static uint32_t default_or_protocol(uint32_t connector_type) {
    if (connector_type == 0x61U) return 2U; /* SINGLE_TMDS_B (HDMI) */
    return 8U;                              /* DP_A */
}

/* =========================================================================
 * Pushbuffer ring helpers
 * ========================================================================= */
typedef struct DispPbBatch {
    NVGPUDisplay *disp;
    uint32_t      ctrl_off;
    uint32_t     *pb;
    uint32_t     *put_dw;
    uint32_t      start_dw;
    bool          is_core;
    uint32_t      head;
} DispPbBatch;

static void disp_pb_wait_space(NVGPUDisplay *disp, uint32_t ctrl_off,
                               uint32_t put_dw, uint32_t need_dw) {
    uint64_t deadline = disp_now_ns() + 250000000ULL;
    while (disp_now_ns() < deadline) {
        uint32_t get_dw = (disp_bar0_rd32(disp, ctrl_off + 4U) >> 2) & 0xFFFU;
        uint32_t free_dw = (get_dw > put_dw)
            ? (get_dw - put_dw - 1U)
            : (NVGPU_DISP_PB_DWORDS - put_dw + get_dw - 1U);
        if (free_dw >= need_dw) return;
#ifdef NVGPU_DISP_MOCK
        return;
#else
        disp_sleep_us(50);
#endif
    }
}

static int disp_pb_begin(NVGPUDisplay *disp, bool is_core, uint32_t head,
                         uint32_t est_dwords, DispPbBatch *b) {
    uint32_t *pb = NULL;
    uint32_t *put_dw = NULL;
    uint32_t ctrl_off = 0;

    if (is_core) {
        pb = (uint32_t *)disp->core_pb.mapped_ptr;
        put_dw = &disp->core_put_dw;
        ctrl_off = NVGPU_DISP_BAR0_CORE_BASE;
    } else {
        pb = (uint32_t *)disp->heads[head].win_pb.mapped_ptr;
        put_dw = &disp->heads[head].win_put_dw;
        ctrl_off = NVGPU_DISP_BAR0_WIN_BASE(head * 2U);
    }
    if (!pb || est_dwords + 4U >= NVGPU_DISP_PB_USABLE_DWORDS) return -EINVAL;

    if (*put_dw + est_dwords + 1U >= NVGPU_DISP_PB_USABLE_DWORDS) {
        /* Wrap ring with EVO JUMP_TO_ZERO (0x20000000) */
        pb[*put_dw] = EVO_DMA_JUMP_TO_ZERO;
        __sync_synchronize();
        disp_bar0_wr32(disp, ctrl_off, 0U);
#ifdef NVGPU_DISP_MOCK
        disp_bar0_wr32(disp, ctrl_off + 4U, 0U);
#endif
        *put_dw = 0U;
    }

    disp_pb_wait_space(disp, ctrl_off, *put_dw, est_dwords + 1U);

    b->disp = disp;
    b->ctrl_off = ctrl_off;
    b->pb = pb;
    b->put_dw = put_dw;
    b->start_dw = *put_dw;
    b->is_core = is_core;
    b->head = head;

    pb[(*put_dw)++] = EVO_DMA_SSDM_SUBDEV0;
    return 0;
}

static inline void disp_pb_mthd(DispPbBatch *b, uint32_t mthd, uint32_t val) {
    uint32_t idx = *b->put_dw;
    b->pb[idx] = EVO_DMA_MTHD_INCR1(mthd);
    b->pb[idx + 1U] = val;
    *b->put_dw = idx + 2U;
}

static void disp_pb_kickoff(DispPbBatch *b) {
    uint32_t end_dw = *b->put_dw;
    __sync_synchronize();
    disp_bar0_wr32(b->disp, b->ctrl_off, end_dw * 4U);
#ifdef NVGPU_DISP_MOCK
    if (b->disp->mock_kickoff_cb) {
        b->disp->mock_kickoff_cb(b->disp, b->is_core, b->head, b->pb, b->start_dw, end_dw);
    } else {
        disp_bar0_wr32(b->disp, b->ctrl_off + 4U, end_dw * 4U);
    }
#endif
}

static int disp_ensure_notif(NVGPUDisplay *disp) {
    if (disp->notif_ready) return 0;
    int rc = disp_alloc_dma_page(disp, &disp->notif_dma);
    if (rc != 0) return rc;
    disp->notif_ready = true;
    return 0;
}

static int disp_alloc_dma_channel(NVGPUDisplay *disp, uint32_t hclass,
                                  uint32_t instance, uint32_t h_obj_buf,
                                  NVGPUDMABuffer *pb_buf, uint32_t *out_h_chan,
                                  uint32_t ctrl_off, uint32_t *out_put_dw) {
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm || !disp->h_disp) return -ENODEV;

    int rc = disp_alloc_dma_page(disp, pb_buf);
    if (rc != 0) return rc;

    uint32_t st = 0;
    Nv2080InternalDispChanPushbufferParams pb_p;
    memset(&pb_p, 0, sizeof(pb_p));
    pb_p.addressSpace     = 1U; /* ADDR_SYSMEM */
    pb_p.physicalAddr     = pb_buf->segments[0].iova;
    pb_p.limit            = NVGPU_DISP_PB_BYTES - 1U;
    pb_p.cacheSnoop       = 1U;
    pb_p.hclass           = hclass;
    pb_p.channelInstance  = instance;
    pb_p.valid            = 1U;
    pb_p.pbTargetAperture = 3U; /* PHYS_PCI_COHERENT */
    pb_p.channelPBSize    = 2U; /* PB_SIZE_16KB */
    pb_p.subDeviceId      = 1U; /* SSDM bit 0 */

    rc = disp_rm_internal_ctrl(disp, NV2080_CTRL_CMD_INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER,
                               &pb_p, sizeof(pb_p), &st);
    if (rc != 0 || st != 0) {
        disp_free_dma_page(disp, pb_buf);
        return -EIO;
    }

    uint32_t h_chan = disp_next_handle(rm);
    Nv50VaioChannelDmaAllocParams alloc_p;
    memset(&alloc_p, 0, sizeof(alloc_p));
    alloc_p.channelInstance = instance;
    alloc_p.hObjectBuffer   = h_obj_buf;
    alloc_p.hObjectNotify   = 0U;
    alloc_p.offset          = 0U;
    alloc_p.pControl        = 0ULL;
    alloc_p.flags           = 0U; /* CONNECT_PB_AT_GRAB_YES */
    alloc_p.channelPBSize   = 2U; /* PB_SIZE_16KB */
    alloc_p.subDeviceId     = 1U;

    rc = nvgpu_rm_alloc(rm, disp->h_disp, h_chan, hclass,
                        &alloc_p, sizeof(alloc_p), &st);
    if (rc != 0 || st != 0) {
        pb_p.valid = 0U;
        uint32_t tmp_st = 0;
        (void)disp_rm_internal_ctrl(disp, NV2080_CTRL_CMD_INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER,
                                    &pb_p, sizeof(pb_p), &tmp_st);
        disp_free_dma_page(disp, pb_buf);
        return -EIO;
    }

    *out_h_chan = h_chan;
    *out_put_dw = (disp_bar0_rd32(disp, ctrl_off + 4U) >> 2) & 0xFFFU;
    return 0;
}

static int disp_ensure_core_chan(NVGPUDisplay *disp) {
    if (disp->h_core_chan) return 0;
    int rc = disp_ensure_notif(disp);
    if (rc != 0) return rc;
    uint32_t core_cls = (disp->info.disp_class & 0xFFF0U) | 0xDU;
    rc = disp_alloc_dma_channel(disp, core_cls, 0U, 0xD1500001U,
                                &disp->core_pb, &disp->h_core_chan,
                                NVGPU_DISP_BAR0_CORE_BASE, &disp->core_put_dw);
    if (rc == 0) disp->info.core_chan_ready = true;
    return rc;
}

static int disp_ensure_win_chan(NVGPUDisplay *disp, uint32_t head) {
    if (head >= NVGPU_DISP_MAX_HEADS) return -EINVAL;
    if (disp->heads[head].h_win_chan) return 0;
    int rc = disp_ensure_notif(disp);
    if (rc != 0) return rc;
    uint32_t win = head * 2U;
    uint32_t win_cls = (disp->info.disp_class & 0xFFF0U) | 0xEU;
    rc = disp_alloc_dma_channel(disp, win_cls, win, 0xD1500101U + win,
                                &disp->heads[head].win_pb,
                                &disp->heads[head].h_win_chan,
                                NVGPU_DISP_BAR0_WIN_BASE(win),
                                &disp->heads[head].win_put_dw);
    if (rc == 0) {
        if (head == 0) disp->h_win_chan = disp->heads[0].h_win_chan;
        disp->info.win_chan_ready = true;
    }
    return rc;
}

static volatile uint32_t *disp_core_notif_ptr(NVGPUDisplay *disp) {
    return (volatile uint32_t *)((uint8_t *)disp->notif_dma.mapped_ptr + NVGPU_DISP_CORE_NOTIF_OFF);
}

static volatile uint32_t *disp_win_notif_ptr(NVGPUDisplay *disp, uint32_t head) {
    return (volatile uint32_t *)((uint8_t *)disp->notif_dma.mapped_ptr + NVGPU_DISP_WIN_NOTIF_OFF(head));
}

static volatile uint64_t *disp_win_rel_sem_ptr(NVGPUDisplay *disp, uint32_t head) {
    return (volatile uint64_t *)((uint8_t *)disp->notif_dma.mapped_ptr + NVGPU_DISP_WIN_REL_SEM_OFF(head));
}

static int disp_core_wait_and_disarm(NVGPUDisplay *disp, uint64_t timeout_ns) {
    volatile uint32_t *notif = disp_core_notif_ptr(disp);
    uint64_t deadline = disp_now_ns() + timeout_ns;
    int rc = -ETIMEDOUT;
    while (disp_now_ns() < deadline) {
#ifndef NVGPU_DISP_MOCK
        NVGPUGsp *gsp = disp->ctx ? nvgpu_ctx_get_gsp(disp->ctx) : NULL;
        if (gsp) nvgpu_gsp_drain_events(gsp);
#endif
        uint32_t w0 = __atomic_load_n((uint32_t *)notif, __ATOMIC_ACQUIRE);
        if (((w0 >> NV_DISP_NOTIFIER_STATUS_SHIFT) & 0x3U) == NV_DISP_NOTIFIER_STATUS_FINISHED) {
            rc = 0;
            break;
        }
        disp_sleep_us(50);
    }

    /* HW bug 1945716: clear Core completion notifier address & control after completion */
    DispPbBatch b;
    if (disp_pb_begin(disp, true, 0U, 10U, &b) == 0) {
        disp_pb_mthd(&b, NVCA7D_SET_SURFACE_ADDRESS_HI_NOTIFIER, 0U);
        disp_pb_mthd(&b, NVCA7D_SET_SURFACE_ADDRESS_LO_NOTIFIER, 0U);
        disp_pb_mthd(&b, NVCA7D_SET_NOTIFIER_CONTROL, 0U);
        disp_pb_kickoff(&b);
    }
    return rc;
}

static void disp_emit_core_notify_update(NVGPUDisplay *disp, DispPbBatch *b) {
    volatile uint32_t *notif = disp_core_notif_ptr(disp);
    __atomic_store_n((uint32_t *)notif, 0U, __ATOMIC_RELEASE);
    uint64_t notif_iova = disp->notif_dma.segments[0].iova + NVGPU_DISP_CORE_NOTIF_OFF;
    disp_pb_mthd(b, NVCA7D_SET_SURFACE_ADDRESS_HI_NOTIFIER, (uint32_t)(notif_iova >> 32));
    disp_pb_mthd(b, NVCA7D_SET_SURFACE_ADDRESS_LO_NOTIFIER,
                 ((uint32_t)notif_iova & ~0xFU) | (3U << 2) | 1U);
    disp_pb_mthd(b, NVCA7D_SET_NOTIFIER_CONTROL, (1U << 12)); /* NOTIFY_ENABLE | MODE_WRITE */
    disp_pb_mthd(b, NVCA7D_SET_INTERLOCK_FLAGS, 0U);
    disp_pb_mthd(b, NVCA7D_SET_WINDOW_INTERLOCK_FLAGS, 0U);
    disp_pb_mthd(b, NVCA7D_UPDATE, 1U); /* RELEASE_ELV_TRUE */
}

#ifndef NVGPU_DISP_MOCK
/* =========================================================================
 * Hardware DisplayPort AUX / Link Training, HDMI Enable, SOR Audio ELD & Cursor
 * ========================================================================= */
static const uint8_t k_dp_rates[] = { 0x06U, 0x0AU, 0x14U, 0x1EU }; /* 1.62, 2.7, 5.4, 8.1 Gbps */

static bool disp_is_dp_output(const NVGPUDisplayOutput *out) {
    return out->or_protocol == 8U || out->or_protocol == 9U ||
           out->connector_type == 0x45U || out->connector_type == 0x46U || out->connector_type == 0x48U;
}

static uint64_t disp_dp_capacity_hz(uint8_t rate_270m, uint8_t lanes) {
    return (uint64_t)rate_270m * 27000000ULL * (uint64_t)lanes * 8ULL / 24ULL * 994ULL / 1000ULL;
}

static bool disp_dp_aux_once(NVGPUDisplay *disp, uint32_t display_id, uint8_t cmd,
                             uint32_t addr, uint8_t *data, uint32_t len,
                             uint8_t *out_reply, uint32_t *out_bytes) {
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm || len > 16U) return false;
    Nv0073DpAuxChCtrlParams a;
    memset(&a, 0, sizeof(a));
    a.displayId  = display_id;
    a.bAddrOnly  = (len == 0) ? 1U : 0U;
    a.cmd        = (uint32_t)(cmd >> 4);
    a.addr       = addr;
    a.size       = (len > 0) ? (len - 1U) : 0U;
    bool is_read = (cmd & 0x10U) != 0;
    if (len > 0 && !is_read && data) memcpy(a.data, data, len);
    uint32_t st = 0;
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_AUXCH_CTRL,
                      &a, sizeof(a), &st) != 0 || st != 0) {
        if (a.retryTimeMs) disp_sleep_us((a.retryTimeMs < 100U ? a.retryTimeMs : 100U) * 1000U);
        return false;
    }
    if (a.replyType == 3U /* AUX_TIMEOUT */ || a.replyType > 15U) return false;
    uint32_t cnt = (a.size < len) ? a.size : len;
    if (is_read && a.replyType == 0U && data && cnt > 0) memcpy(data, a.data, cnt);
    if (out_reply) *out_reply = (uint8_t)a.replyType;
    if (out_bytes) *out_bytes = cnt;
    return true;
}

static bool disp_dp_aux_req(NVGPUDisplay *disp, uint32_t display_id, uint8_t cmd,
                            uint32_t addr, uint8_t *data, uint32_t len) {
    bool is_read = (cmd & 0x10U) != 0;
    for (unsigned lost = 0, defer = 0; lost < 8U && defer < 80U; ) {
        uint8_t rep = 0;
        uint32_t got = 0;
        if (!disp_dp_aux_once(disp, display_id, cmd, addr, data, len, &rep, &got)) {
            ++lost;
            disp_sleep_us(1000);
        } else if (rep & 0xAU) {
            ++defer;
            disp_sleep_us(500);
        } else if (rep != 0U) {
            return false;
        } else if (!is_read || got == len) {
            return true;
        } else if (got == 0U) {
            ++defer;
            disp_sleep_us(500);
        } else {
            data += got;
            if (cmd >= 0x80U) addr += got;
            len -= got;
        }
    }
    return false;
}

static bool disp_dp_read(NVGPUDisplay *disp, uint32_t display_id, uint32_t addr,
                         uint8_t *out_buf, uint32_t bytes) {
    while (bytes > 0) {
        uint32_t n = (bytes < 16U) ? bytes : 16U;
        if (!disp_dp_aux_req(disp, display_id, 0x90U, addr, out_buf, n)) return false;
        addr += n;
        out_buf += n;
        bytes -= n;
    }
    return true;
}

static bool disp_dp_write1(NVGPUDisplay *disp, uint32_t display_id, uint32_t addr, uint8_t val) {
    return disp_dp_aux_req(disp, display_id, 0x80U, addr, &val, 1U);
}

static bool disp_dp_read_edid_block(NVGPUDisplay *disp, uint32_t display_id,
                                    uint32_t block_idx, uint8_t *out_128) {
    uint8_t off = (uint8_t)(block_idx * 128U);
    bool ok = disp_dp_aux_req(disp, display_id, 0x00U | 0x40U, 0x50U, &off, 1U);
    for (uint32_t at = 0; ok && at < 128U; at += 16U) {
        uint8_t cmd = (at < 112U) ? (0x10U | 0x40U) : 0x10U;
        ok = disp_dp_aux_req(disp, display_id, cmd, 0x50U, out_128 + at, 16U);
    }
    if (!ok) {
        uint8_t dummy = 0;
        (void)disp_dp_aux_once(disp, display_id, 0x00U, 0x50U, &dummy, 0U, NULL, NULL);
    }
    return ok;
}

static void disp_dp_probe_sink(NVGPUDisplay *disp, NVGPUDisplayOutput *out) {
    /* Inspect LTTPR repeaters (0xF0000..0xF0007) */
    uint8_t lttpr[8] = { 0 };
    if (disp_dp_read(disp, out->display_id, 0xF0000U, lttpr, sizeof(lttpr)) &&
        lttpr[0] >= 0x14U && lttpr[2] != 0U) {
        for (uint32_t i = 0; i < 8U; i++) {
            if (lttpr[2] == (uint8_t)(0x80U >> i)) out->dp_repeaters = (uint8_t)(i + 1U);
        }
        (void)disp_dp_write1(disp, out->display_id, 0xF0003U, 0x55U);
        if (out->dp_repeaters && !disp_dp_write1(disp, out->display_id, 0xF0003U, 0xAAU)) {
            out->dp_repeaters = 0;
            (void)disp_dp_write1(disp, out->display_id, 0xF0003U, 0x55U);
        }
    }

    uint8_t dpcd[16] = { 0 };
    if (!disp_dp_read(disp, out->display_id, 0x000U, dpcd, sizeof(dpcd))) return;
    if (dpcd[14] & 0x80U) (void)disp_dp_read(disp, out->display_id, 0x2200U, dpcd, sizeof(dpcd));

    uint8_t max_rate = 0;
    for (size_t i = 0; i < sizeof(k_dp_rates); i++) {
        if (k_dp_rates[i] <= dpcd[1]) max_rate = k_dp_rates[i];
    }
    uint8_t lanes = dpcd[2] & 0x1FU;
    if (out->dp_repeaters && (lttpr[4] & 0x1FU) && (lttpr[4] & 0x1FU) < lanes)
        lanes = lttpr[4] & 0x1FU;
    if (out->dp_repeaters && lttpr[1] > 0 && max_rate > lttpr[1]) {
        uint8_t capped = k_dp_rates[0];
        for (size_t i = 0; i < sizeof(k_dp_rates); i++) {
            if (k_dp_rates[i] <= lttpr[1]) capped = k_dp_rates[i];
        }
        max_rate = capped;
    }

    out->dp_max_rate = max_rate ? max_rate : 0x14U;
    out->dp_max_lanes = (lanes == 1U || lanes == 2U || lanes == 4U) ? lanes : 4U;
    out->dp_enhanced_frame = (dpcd[2] & 0x80U) != 0;

    /* Check downstream branch port presence */
    if (dpcd[5] & 1U) {
        uint8_t sink_cnt = 0;
        if (disp_dp_read(disp, out->display_id, 0x200U, &sink_cnt, 1U) && (sink_cnt & 0x3FU) == 0U) {
            out->connected = false;
            return;
        }
    }

    /* Fallback EDID read over I2C-over-AUX if GSP GET_EDID_V2 did not populate EDID */
    if (!out->edid_valid) {
        uint8_t blk[256];
        memset(blk, 0, sizeof(blk));
        if (disp_dp_read_edid_block(disp, out->display_id, 0U, blk)) {
            uint32_t sz = 128U;
            if (blk[126] > 0 && disp_dp_read_edid_block(disp, out->display_id, 1U, blk + 128U))
                sz = 256U;
            memcpy(out->edid, blk, sz);
            out->edid_size = sz;
            parse_edid_preferred_timing(out);
        }
    }
}

static bool disp_dp_train_target(NVGPUDisplay *disp, const NVGPUDisplayOutput *out,
                                 uint32_t target, uint8_t rate, uint8_t lanes) {
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm) return false;
    for (int tries = 0; tries < 3; tries++) {
        Nv0073DpCtrlParams t;
        memset(&t, 0, sizeof(t));
        t.displayId = out->display_id;
        /* SET_LANE_COUNT (1) | SET_LINK_BW (2) | TRAIN_PHY_REPEATER (1<<13) | ENHANCED_FRAMING (1<<7) */
        t.cmd  = 1U | 2U | (1U << 13) | (out->dp_enhanced_frame ? (1U << 7) : 0U);
        t.data = (uint32_t)lanes | ((uint32_t)rate << 8) | (target << 19);
        uint32_t st = 0;
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_CTRL,
                          &t, sizeof(t), &st) == 0 && st == 0) {
            return t.err == 0U;
        }
        if (!t.retryTimeMs) return false;
        disp_sleep_us((t.retryTimeMs < 1000U ? t.retryTimeMs : 1000U) * 1000U);
    }
    return false;
}

static void disp_dp_end_link(NVGPUDisplay *disp, NVGPUDispHeadState *hs) {
    if (!hs->dp_link_active || !hs->display_id) return;
    NVGPUDisplayOutput dummy;
    memset(&dummy, 0, sizeof(dummy));
    dummy.display_id = hs->display_id;
    (void)disp_dp_train_target(disp, &dummy, 0U, hs->dp_link_rate ? hs->dp_link_rate : 0x06U, 0U);
    hs->dp_link_active = false;
    hs->dp_link_rate = 0;
    hs->dp_link_lanes = 0;
}

static int disp_dp_start_link(NVGPUDisplay *disp, uint32_t head,
                              const NVGPUDisplayOutput *out, const NVGPUDisplayMode *m) {
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm) return -ENODEV;

    uint8_t max_rate  = out->dp_max_rate  ? out->dp_max_rate  : 0x14U;
    uint8_t max_lanes = out->dp_max_lanes ? out->dp_max_lanes : 4U;
    uint8_t chosen_rate = 0, chosen_lanes = 0;

    for (uint32_t attempt = 0; attempt < 4U && !chosen_lanes; attempt++) {
        if (attempt > 0) {
            (void)disp_dp_write1(disp, out->display_id, 0x600U, 2U); /* SET_POWER D3 */
            disp_sleep_us(50000U + attempt * 50000U);
        }
        (void)disp_dp_write1(disp, out->display_id, 0x600U, 1U); /* SET_POWER D0 */
        disp_sleep_us(1000U);

        for (uint8_t lanes = max_lanes; lanes > 0 && !chosen_lanes; lanes /= 2U) {
            for (size_t ri = sizeof(k_dp_rates); ri-- > 0 && !chosen_lanes; ) {
                uint8_t rate = k_dp_rates[ri];
                if (rate > max_rate || m->pixel_clock_hz > disp_dp_capacity_hz(rate, lanes))
                    continue;
                bool ok = true;
                for (uint32_t tgt = (uint32_t)out->dp_repeaters + 1U; ok && tgt-- > 0; ) {
                    ok = disp_dp_train_target(disp, out, tgt, rate, lanes);
                }
                if (ok) {
                    chosen_rate = rate;
                    chosen_lanes = lanes;
                }
            }
        }
    }
    if (!chosen_lanes) {
        fprintf(stderr, "[disp] DisplayPort link training failed on display 0x%x\n", out->display_id);
        return -EIO;
    }

    /* Compute SST TU=64 watermark & hblank/vblank symbol counts (nouveau nv50_sor_dp_watermark_sst) */
    const uint64_t k_one = 100000ULL, k_depth = 24ULL;
    uint64_t pixels  = m->pixel_clock_hz;
    uint64_t symbols = (uint64_t)chosen_rate * 27000000ULL;
    uint64_t lanes   = chosen_lanes;
    uint64_t full    = pixels * k_depth * k_one / (8ULL * symbols * lanes);
    uint64_t unit    = full * 64ULL * (k_one - full) / k_one;
    uint64_t wm      = (disp->more_watermark ? 8ULL : 2ULL) +
                       (2ULL * (k_depth * k_one / (8ULL * lanes)) + unit) / k_one;
    uint32_t min_wm  = disp->more_watermark ? 22U : 20U;
    if (wm < min_wm) wm = min_wm;
    if (wm > 39ULL) wm = 39ULL;

    uint64_t steering   = (m->width % lanes) ? ((lanes - (m->width % lanes)) * k_depth) : 0ULL;
    uint64_t blank_bits = 24ULL * lanes * (out->dp_enhanced_frame ? 2ULL : 1ULL) + 24ULL * 4ULL + steering;
    uint64_t least      = blank_bits * k_one / (8ULL * lanes) * pixels / symbols / k_one + 12ULL;
    uint64_t blank      = m->h_blank;
    int64_t  h_sym      = (blank > least)
                              ? ((int64_t)((blank - least) * symbols / pixels) - 4 -
                                 (lanes == 1 ? 9 : (lanes == 2 ? 6 : 3)))
                              : 0;
    int64_t  v_sym      = (m->width > 40U)
                              ? ((int64_t)((m->width - 40ULL) * symbols / pixels) - 1 -
                                 (lanes == 1 ? 39 : (lanes == 2 ? 21 : 12)))
                              : 0;

    Nv0073DpConfigureStreamParams cs;
    memset(&cs, 0, sizeof(cs));
    cs.head            = head;
    cs.sorIndex        = out->or_index;
    cs.dpLink          = (out->or_protocol == 9U) ? 1U : 0U;
    cs.bEnableOverride = 1U;
    cs.hBlankSym       = (h_sym > 0) ? (uint32_t)h_sym : 0U;
    cs.vBlankSym       = (v_sym > 0) ? (uint32_t)v_sym : 0U;
    cs.bEnhancedFraming = out->dp_enhanced_frame ? 1U : 0U;
    cs.tuSize          = 64U;
    cs.waterMark       = (uint32_t)wm;
    uint32_t st = 0;
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_CONFIGURE_STREAM,
                      &cs, sizeof(cs), &st) != 0 || st != 0) {
        fprintf(stderr, "[disp] DP_CONFIGURE_STREAM failed: status=0x%x\n", st);
        return -EIO;
    }

    NVGPUDispHeadState *hs = &disp->heads[head];
    hs->dp_link_active = true;
    hs->dp_link_rate   = chosen_rate;
    hs->dp_link_lanes  = chosen_lanes;
    printf("[disp] DisplayPort link trained: %u lanes @ %.2f Gbps (watermark=%u)\n",
           chosen_lanes, (double)chosen_rate * 0.27, (unsigned)wm);
    return 0;
}

static void disp_hdmi_enable(NVGPUDisplay *disp, uint32_t head,
                             const NVGPUDisplayOutput *out, const NVGPUDisplayMode *m) {
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm) return;
    uint32_t st = 0;

    uint32_t infoframe = NVGPU_DISP_BAR0_INFOFRAME(head);
    disp_bar0_wr32(disp, infoframe, disp_bar0_rd32(disp, infoframe) & ~1U);

    if (!out->is_hdmi_sink && out->connector_type != 0x61U) return;

    Nv0073SetHdmiSinkCapsParams sc = { .subDeviceInstance = 0, .displayId = out->display_id, .caps = 0 };
    (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_SET_HDMI_SINK_CAPS,
                        &sc, sizeof(sc), &st);

    Nv0073SetHdmiEnableParams en;
    memset(&en, 0, sizeof(en));
    en.displayId = out->display_id;
    en.enable    = 1U;
    (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_SET_HDMI_ENABLE,
                        &en, sizeof(en), &st);

    /* Program RGB full-range AVI InfoFrame into display engine head packet registers */
    uint8_t info[17] = { 0x82U, 2U, 13U, 0U, 0x10U, 0x08U, 0x08U };
    if (m->width * 9U == m->height * 16U) info[5] |= 0x20U;
    uint8_t sum = 0;
    for (size_t i = 0; i < sizeof(info); i++) sum = (uint8_t)(sum + info[i]);
    info[3] = (uint8_t)(0U - sum);

    uint32_t w0 = (uint32_t)info[0] | ((uint32_t)info[1] << 8) | ((uint32_t)info[2] << 16);
    uint32_t w1 = (uint32_t)info[3] | ((uint32_t)info[4] << 8) | ((uint32_t)info[5] << 16) | ((uint32_t)info[6] << 24);
    uint32_t w2 = (uint32_t)info[7] | ((uint32_t)info[8] << 8) | ((uint32_t)info[9] << 16);
    uint32_t w3 = (uint32_t)info[10] | ((uint32_t)info[11] << 8) | ((uint32_t)info[12] << 16) | ((uint32_t)info[13] << 24);
    uint32_t w4 = (uint32_t)info[14] | ((uint32_t)info[15] << 8) | ((uint32_t)info[16] << 16);
    disp_bar0_wr32(disp, infoframe + 0x08U, w0);
    disp_bar0_wr32(disp, infoframe + 0x0CU, w1);
    disp_bar0_wr32(disp, infoframe + 0x10U, w2);
    disp_bar0_wr32(disp, infoframe + 0x14U, w3);
    disp_bar0_wr32(disp, infoframe + 0x18U, w4);
    disp_bar0_wr32(disp, infoframe, disp_bar0_rd32(disp, infoframe) | 1U);
}

static void disp_clear_uefi_sors(NVGPUDisplay *disp) {
    if (disp->uefi_sors_cleared) return;
    disp->uefi_sors_cleared = true;
    uint32_t armed_mask = 0;
    for (uint32_t i = 0; i < 4U; i++) {
        if (disp_bar0_rd32(disp, 0x00688300U + i * 0x20U) & 0xFFU)
            armed_mask |= (1U << i);
    }
    if (!armed_mask) return;
    DispPbBatch b;
    if (disp_pb_begin(disp, true, 0U, 24U, &b) == 0) {
        for (uint32_t i = 0; i < 4U; i++) {
            if (armed_mask & (1U << i))
                disp_pb_mthd(&b, NVCA7D_SOR_SET_CONTROL(i), 0U);
        }
        disp_emit_core_notify_update(disp, &b);
        disp_pb_kickoff(&b);
        (void)disp_core_wait_and_disarm(disp, 1000000000ULL);
    }
}

static void disp_stop_audio(NVGPUDisplay *disp, uint32_t head) {
    NVGPUDispHeadState *hs = &disp->heads[head];
    if (!hs->audio_active || !hs->display_id) return;
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm) return;
    uint32_t st = 0;

    Nv0073SetEldAudioCapsParams none;
    memset(&none, 0, sizeof(none));
    none.displayId   = hs->display_id;
    none.deviceEntry = head;
    (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DFP_SET_ELD_AUDIO_CAPS,
                        &none, sizeof(none), &st);
    if (hs->audio_on_dp) {
        Nv0073DpSetAudioMuteParams m = { .displayId = hs->display_id, .mute = 1U };
        (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_SET_AUDIO_MUTESTREAM,
                            &m, sizeof(m), &st);
        Nv0073DfpSetAudioEnableParams ae = { .displayId = hs->display_id, .enable = 0U };
        (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DFP_SET_AUDIO_ENABLE,
                            &ae, sizeof(ae), &st);
    } else {
        Nv0073HdmiAudioMuteParams m = { .displayId = hs->display_id, .mute = 1U };
        (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_SET_HDMI_AUDIO_MUTESTREAM,
                            &m, sizeof(m), &st);
    }
    hs->audio_active = false;
}

static void disp_start_audio(NVGPUDisplay *disp, uint32_t head, const NVGPUDisplayOutput *out) {
    if (!out->audio_supported) return;
    const bool is_dp = disp_is_dp_output(out);
    if (!is_dp && !out->is_hdmi_sink && out->connector_type != 0x61U) return;

    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm) return;
    uint32_t st = 0;

    if (is_dp) {
        Nv0073DfpSetAudioEnableParams ae = { .displayId = out->display_id, .enable = 1U };
        (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DFP_SET_AUDIO_ENABLE,
                            &ae, sizeof(ae), &st);
        Nv0073DpSetAudioMuteParams m = { .displayId = out->display_id, .mute = 0U };
        (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_SET_AUDIO_MUTESTREAM,
                            &m, sizeof(m), &st);
    } else {
        Nv0073SetOdPacketParams gcp;
        memset(&gcp, 0, sizeof(gcp));
        gcp.displayId = out->display_id;
        gcp.transmitControl = 1U;
        gcp.packetSize = 10U;
        gcp.targetHead = head;
        gcp.aPacket[0] = 3U;
        gcp.aPacket[3] = 0x10U; /* Clear_AVMUTE */
        (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET,
                            &gcp, sizeof(gcp), &st);

        Nv0073HdmiAudioMuteParams m = { .displayId = out->display_id, .mute = 0U };
        (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_SET_HDMI_AUDIO_MUTESTREAM,
                            &m, sizeof(m), &st);

        uint32_t infoframe = NVGPU_DISP_BAR0_INFOFRAME(head);
        disp_bar0_wr32(disp, infoframe + 0xC0U, disp_bar0_rd32(disp, infoframe + 0xC0U) & ~1U);
        disp_bar0_wr32(disp, infoframe + 0xCCU, 0x10U);
        disp_bar0_wr32(disp, infoframe + 0xC0U, disp_bar0_rd32(disp, infoframe + 0xC0U) | 1U);
    }

    /* Construct CEA-861-D / HDA 1.0a 7.3.3.34.1 ELD record for PCI Function .1 HDA codec */
    Nv0073SetEldAudioCapsParams caps;
    memset(&caps, 0, sizeof(caps));
    caps.displayId = out->display_id;
    const char *mname = out->monitor_name[0] ? out->monitor_name : "NVIDIA Display";
    size_t nlen = strlen(mname);
    if (nlen > 16U) nlen = 16U;

    uint8_t *e = caps.bufferELD;
    e[0]  = (uint8_t)(2U << 3); /* ELD_Ver = CEA-861-D */
    e[4]  = (uint8_t)((3U << 5) | nlen); /* CEA_EDID_Ver=3, MNL=nlen */
    e[5]  = (uint8_t)((1U << 4) | (is_dp ? (1U << 2) : 0U)); /* SAD_Count=1, Conn_Type=(DP?1:0) */
    e[7]  = out->audio_speakers ? out->audio_speakers : 0x01U; /* FL/FR */
    e[16] = (uint8_t)(out->edid_mfg_id & 0xFFU);
    e[17] = (uint8_t)(out->edid_mfg_id >> 8);
    e[18] = (uint8_t)(out->edid_product_id & 0xFFU);
    e[19] = (uint8_t)(out->edid_product_id >> 8);
    memcpy(e + 20U, mname, nlen);
    e[20U + nlen] = (uint8_t)((1U << 3) | 1U); /* LPCM, 2 channels */
    e[21U + nlen] = out->audio_pcm_rates ? out->audio_pcm_rates : 0x07U;
    e[22U + nlen] = (uint8_t)(out->audio_pcm_bits | 0x01U);
    e[2]  = (uint8_t)((16U + nlen + 3U + 3U) / 4U);

    caps.numELDSize       = sizeof(caps.bufferELD);
    caps.maxFreqSupported = 3U; /* 48 kHz */
    caps.ctrl             = 3U; /* PD=1 | ELDV=1 */
    caps.deviceEntry      = head;
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DFP_SET_ELD_AUDIO_CAPS,
                      &caps, sizeof(caps), &st) == 0 && st == 0) {
        NVGPUDispHeadState *hs = &disp->heads[head];
        hs->audio_active = true;
        hs->audio_on_dp  = is_dp;
        printf("[disp] Enabled %s audio + ELD ('%s') on head %u\n",
               is_dp ? "DisplayPort" : "HDMI", mname, head);
    }
}

static int disp_ensure_cursor_chan(NVGPUDisplay *disp, uint32_t head) {
    if (head >= NVGPU_DISP_MAX_HEADS) return -EINVAL;
    if (disp->heads[head].h_cursor_chan) return 0;
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm || !disp->h_disp) return -ENODEV;

    uint32_t cur_cls = (disp->info.disp_class & 0xFFF0U) | 0xAU; /* e.g. 0xCA7A */
    uint32_t st = 0;
    Nv2080InternalDispChanPushbufferParams pb_p;
    memset(&pb_p, 0, sizeof(pb_p));
    pb_p.hclass          = cur_cls;
    pb_p.channelInstance = head;
    pb_p.subDeviceId     = 1U;
    if (disp_rm_internal_ctrl(disp, NV2080_CTRL_CMD_INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER,
                              &pb_p, sizeof(pb_p), &st) != 0 || st != 0) {
        return -EIO;
    }

    uint32_t h_cur = disp_next_handle(rm);
    Nv50VaioChannelPioAllocParams pio_p = {
        .channelInstance = head,
        .hObjectNotify   = 0U,
        .pControl        = 0ULL,
    };
    if (nvgpu_rm_alloc(rm, disp->h_disp, h_cur, cur_cls, &pio_p, sizeof(pio_p), &st) != 0 || st != 0)
        return -EIO;

    disp->heads[head].h_cursor_chan = h_cur;
    return 0;
}
#endif /* !NVGPU_DISP_MOCK */

/* =========================================================================
 * Probing & Initialization
 * ========================================================================= */
int nvgpu_disp_probe(NVGPUDisplay *disp, NVGPUDisplayInfo *out_info) {
    if (!disp || !disp->ctx) return -1;
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm) return -ENODEV;
    uint32_t st = 0;

    if (out_info) memset(out_info, 0, sizeof(*out_info));
    memset(disp->info.outputs, 0, sizeof(disp->info.outputs));
    disp->info.num_heads = 0;
    disp->info.num_outputs    = 0;
    disp->info.supported_mask = 0;
    disp->info.connected_mask = 0;

    /* 1. Query number of display heads (must remain call #1 for mock fault test) */
    Nv0073NumHeadsParams nh;
    memset(&nh, 0, sizeof(nh));
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_GET_NUM_HEADS,
                      &nh, sizeof(nh), &st) == 0 && !st) {
        disp->info.num_heads = nh.numHeads;
    }

    /* 2. Query supported display ID bitmask (must remain call #2 for mock fault test) */
    Nv0073SupportedParams sup;
    memset(&sup, 0, sizeof(sup));
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED,
                      &sup, sizeof(sup), &st) == 0 && !st) {
        disp->info.supported_mask = sup.displayMask;
    } else return -EIO;

    /* 3. Query currently connected (hotplug) display ID bitmask */
    Nv0073ConnectStateParams cs;
    memset(&cs, 0, sizeof(cs));
    cs.displayMask = disp->info.supported_mask;
    if (disp->info.supported_mask != 0) {
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE,
                          &cs, sizeof(cs), &st) != 0 || st) return -EIO;
        disp->info.connected_mask = cs.displayMask & disp->info.supported_mask;
    }

    /* 4. Enumerate each supported display output + connector + OR + EDID */
    uint32_t mask = disp->info.supported_mask;
    while (mask != 0 && disp->info.num_outputs < NVGPU_DISP_MAX_OUTPUTS) {
        uint32_t bit = mask & (~mask + 1U);
        mask &= ~bit;

        NVGPUDisplayOutput *out = &disp->info.outputs[disp->info.num_outputs++];
        memset(out, 0, sizeof(*out));
        out->display_id = bit;
        out->connected  = (disp->info.connected_mask & bit) != 0;

        Nv0073GetTypeParams tp = { .subDeviceInstance = 0, .displayId = bit, .displayType = 0 };
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_GET_TYPE,
                          &tp, sizeof(tp), &st) == 0 && !st) {
            out->display_type = tp.displayType;
        }

        Nv0073GetConnectorDataParams cd;
        memset(&cd, 0, sizeof(cd));
        cd.displayId = bit;
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA,
                          &cd, sizeof(cd), &st) == 0 && !st && cd.count > 0) {
            out->connector_type = cd.data[0].type;
        }

        if (out->connected) {
            Nv0073OrGetInfoParams ori;
            memset(&ori, 0, sizeof(ori));
            ori.displayId = bit;
            if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_OR_GET_INFO,
                              &ori, sizeof(ori), &st) == 0 && !st && ori.type != 0) {
                out->or_index = ori.index;
                out->or_type = ori.type;
                out->or_protocol = ori.protocol ? ori.protocol : default_or_protocol(out->connector_type);
            } else {
                out->or_index = 0U;
                out->or_type = 2U; /* SOR */
                out->or_protocol = default_or_protocol(out->connector_type);
            }

            Nv0073GetEdidV2Params *ed = (Nv0073GetEdidV2Params *)calloc(1, sizeof(*ed));
            if (ed) {
                ed->displayId  = bit;
                ed->bufferSize = sizeof(ed->edidBuffer);
                if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2,
                                  ed, sizeof(*ed), &st) == 0 && !st && ed->bufferSize >= 128) {
                    uint32_t cpy = ed->bufferSize > sizeof(out->edid) ? sizeof(out->edid) : ed->bufferSize;
                    memcpy(out->edid, ed->edidBuffer, cpy);
                    out->edid_size  = cpy;
                    parse_edid_preferred_timing(out);
                }
                free(ed);
            }
#ifndef NVGPU_DISP_MOCK
            if (disp_is_dp_output(out)) {
                disp_dp_probe_sink(disp, out);
            }
#endif
        }
    }

    if (out_info) *out_info = disp->info;
    return 0;
}

int nvgpu_disp_init(NVGPUContext *ctx, NVGPUDisplay **out_disp, NVGPUDisplayInfo *out_info) {
    if (!ctx || !out_disp) return -1;
    *out_disp = NULL;

    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    if (!rm || !rm->h_device) return -1;

    NVGPUDisplay *disp = (NVGPUDisplay *)calloc(1, sizeof(*disp));
    if (!disp) return -1;
    disp->ctx = ctx;

    uint32_t st = 0;

#ifndef NVGPU_DISP_MOCK
    /* Register 64 KiB physical VRAM display instance memory block before opening NvDisplay */
    if (nvgpu_vram_alloc_phys(rm, NVGPU_DISP_INST_MEM_BYTES, NVGPU_DISP_INST_MEM_BYTES,
                              &disp->inst_vram_pa) == 0 && disp->inst_vram_pa) {
        nvgpu_vram_zero(rm, disp->inst_vram_pa, NVGPU_DISP_INST_MEM_BYTES);
        Nv2080InternalDispWriteInstMemParams im = {
            .instMemPhysAddr     = disp->inst_vram_pa,
            .instMemSize         = NVGPU_DISP_INST_MEM_BYTES,
            .instMemAddrSpace    = 2U, /* ADDR_FBMEM */
            .instMemCpuCacheAttr = 2U, /* WC */
        };
        (void)disp_rm_internal_ctrl(disp, NV2080_CTRL_CMD_INTERNAL_DISPLAY_WRITE_INST_MEM,
                                    &im, sizeof(im), &st);
    }
#endif

    /* 1. Allocate NV04_DISPLAY_COMMON (0x0073) under h_device */
    disp->h_disp_common = disp_next_handle(rm);
    if (nvgpu_rm_alloc(rm, rm->h_device, disp->h_disp_common, NV04_DISPLAY_COMMON,
                       NULL, 0, &st) != 0 || st) {
        fprintf(stderr, "[disp] NV04_DISPLAY_COMMON (0x0073) alloc failed: status=0x%x\n", st);
        disp->h_disp_common = 0;
        free(disp);
        return -1;
    }

    /* 2. Probe Blackwell NvDisplay class (GB205 uses NVCA70_DISPLAY 0xCA70) */
    const uint32_t disp_classes[] = {
        NVCA70_DISPLAY, NVC970_DISPLAY, NVCB70_DISPLAY,
        NVCC70_DISPLAY, NVCE70_DISPLAY, NVC770_DISPLAY
    };
    for (size_t i = 0; i < sizeof(disp_classes) / sizeof(disp_classes[0]); i++) {
        uint32_t h = disp_next_handle(rm);
        if (nvgpu_rm_alloc(rm, rm->h_device, h, disp_classes[i], NULL, 0, &st) == 0 && !st) {
            disp->h_disp          = h;
            disp->info.disp_class = disp_classes[i];
            break;
        }
    }

    int rc = nvgpu_disp_probe(disp, out_info);
    if (rc != 0) {
        nvgpu_disp_destroy(disp);
        return rc;
    }

#ifndef NVGPU_DISP_MOCK
    /* Enable driver-managed DisplayPort link training & query watermark limits */
    Nv0073DpSetManualParams man = { .subDeviceInstance = 0U };
    (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_SET_MANUAL_DISPLAYPORT,
                        &man, sizeof(man), &st);
    Nv0073DpGetCapsParams dpcaps;
    memset(&dpcaps, 0, sizeof(dpcaps));
    dpcaps.sorIndex = ~0U;
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_GET_CAPS,
                      &dpcaps, sizeof(dpcaps), &st) == 0 && !st) {
        disp->more_watermark = dpcaps.bHasIncreasedWatermarkLimits != 0;
    }
#endif

    printf("[disp] NV_DISPLAY online: common=0x0073 class=0x%04x heads=%u supported=0x%x connected=0x%x (%u outputs)\n",
           disp->info.disp_class, disp->info.num_heads,
           disp->info.supported_mask, disp->info.connected_mask, disp->info.num_outputs);

    *out_disp = disp;
    return 0;
}

/* =========================================================================
 * Core (*7D) Modesetting
 * ========================================================================= */
int nvgpu_disp_modeset(NVGPUDisplay *disp, uint32_t display_id, uint32_t mode_index) {
    if (!disp || !disp->ctx || !display_id) return -EINVAL;
    NVGPUDisplayOutput *out = find_connected_output_mut(disp, display_id);
    if (!out) return -ENODEV;
    if (!disp->h_disp) return -ENOTSUP;
    if (mode_index >= out->num_modes) return -EINVAL;

    int head_i = pick_head_for_display(disp, display_id);
    if (head_i < 0) return head_i;
    uint32_t head = (uint32_t)head_i;
    uint32_t win = head * 2U;

    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm) return -ENODEV;

    /* Assign SOR via GSP-RM & confirm OR index/protocol */
    uint32_t st = 0;
    uint32_t or_index = out->or_index;
    uint32_t or_protocol = out->or_protocol ? out->or_protocol : default_or_protocol(out->connector_type);

    Nv0073DfpAssignSorParams asor;
    memset(&asor, 0, sizeof(asor));
    asor.displayId = display_id;
    asor.flags = out->audio_supported ? 1U : 0U;
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DFP_ASSIGN_SOR,
                      &asor, sizeof(asor), &st) == 0 && !st) {
        for (uint32_t i = 0; i < 4; i++) {
            if ((asor.sorAssignListWithTag[i].displayMask & display_id) ||
                (asor.sorAssignList[i] & display_id)) {
                or_index = i;
                break;
            }
        }
    }

    Nv0073OrGetInfoParams ori;
    memset(&ori, 0, sizeof(ori));
    ori.displayId = display_id;
    ori.index = or_index;
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_OR_GET_INFO,
                      &ori, sizeof(ori), &st) == 0 && !st && ori.type != 0) {
        or_index = ori.index;
        if (ori.protocol) or_protocol = ori.protocol;
    }
    out->or_index = or_index;
    out->or_type = 2U;
    out->or_protocol = or_protocol;

    int rc = disp_ensure_core_chan(disp);
    if (rc != 0) return rc;
    rc = disp_ensure_win_chan(disp, head);
    if (rc != 0) return rc;

    const NVGPUDisplayMode *m = &out->modes[mode_index];
#ifndef NVGPU_DISP_MOCK
    disp_stop_audio(disp, head);
    disp_dp_end_link(disp, &disp->heads[head]);
    disp_clear_uefi_sors(disp);
    (void)disp_ensure_cursor_chan(disp, head);
    if (disp_is_dp_output(out)) {
        rc = disp_dp_start_link(disp, head, out, m);
        if (rc != 0) return rc;
    } else {
        disp_hdmi_enable(disp, head, out, m);
    }
#endif
    uint32_t h_total = m->width + m->h_blank;
    uint32_t v_total = m->height + m->v_blank;
    uint32_t h_sync_start = m->width + m->h_sync_offset;
    uint32_t v_sync_start = m->height + m->v_sync_offset;
    uint32_t sync_end_x = (m->h_sync_width ? m->h_sync_width : 1U) - 1U;
    uint32_t sync_end_y = (m->v_sync_width ? m->v_sync_width : 1U) - 1U;
    uint32_t blank_end_x = (h_total > h_sync_start) ? (h_total - h_sync_start - 1U) : 0U;
    uint32_t blank_end_y = (v_total > v_sync_start) ? (v_total - v_sync_start - 1U) : 0U;
    uint32_t blank_start_x = blank_end_x + m->width;
    uint32_t blank_start_y = blank_end_y + m->height;
    uint32_t pclk_lo = (uint32_t)(m->pixel_clock_hz & 0x7FFFFFFFULL);
    uint32_t pclk_hi = (uint32_t)((m->pixel_clock_hz >> 31) & 0xFULL);

    const bool is_ca_or_newer = disp->info.disp_class >= NVCA70_DISPLAY;
    const uint32_t est_mthds = 72U;
    DispPbBatch b;
    rc = disp_pb_begin(disp, true, head, 1U + est_mthds * 2U, &b);
    if (rc != 0) return rc;

    if (is_ca_or_newer) {
        /* Clear inactive head tile & phywin defaults so no tile collides (XID 56) */
        for (uint32_t h = 0; h < NVGPU_DISP_MAX_HEADS; h++) {
            if (h != head && !disp->heads[h].active)
                disp_pb_mthd(&b, NVCA7D_HEAD_SET_TILE_MASK(h), 0U);
        }
        for (uint32_t w = 0; w < NVGPU_DISP_MAX_WINS; w++) {
            uint32_t owner_h = w / 2U;
            if (w != win && (owner_h >= NVGPU_DISP_MAX_HEADS || !disp->heads[owner_h].active)) {
                disp_pb_mthd(&b, NVCA7D_WINDOW_SET_PHYSICAL(w), 0U);
                disp_pb_mthd(&b, NVCA7D_WINDOW_SET_CONTROL(w), 0xFU); /* OWNER_NONE */
            }
        }
        disp_pb_mthd(&b, NVCA7D_HEAD_SET_TILE_MASK(head), 1U << head);
        disp_pb_mthd(&b, NVCA7D_WINDOW_SET_PHYSICAL(win), 1U << win);
        disp_pb_mthd(&b, NVCA7D_TILE_SET_TILE_SIZE(head), (m->width << 16) | 0U);
    }

    /* Window ownership & usage bounds */
    disp_pb_mthd(&b, NVCA7D_WINDOW_SET_CONTROL(win), head);
    disp_pb_mthd(&b, NVCA7D_WINDOW_SET_WINDOW_FORMAT_USAGE_BOUNDS(win), 0x0FU); /* RGB packed 1/2/4/8 BPP */
    disp_pb_mthd(&b, NVCA7D_WINDOW_SET_MAX_INPUT_SCALE_FACTOR(win), (1024U << 16) | 1024U);
    disp_pb_mthd(&b, NVCA7D_WINDOW_SET_WINDOW_USAGE_BOUNDS(win),
                 (m->width & 0x7FFFU) | (1U << 20)); /* TAPS_2, UPSCALING_FALSE, PITCH_BLOCKLINEAR */

    /* Raster timings & pixel clock */
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_OVERSCAN_COLOR(head), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_DESKTOP_COLOR_ALPHA_RED(head), 0xFFU);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_DESKTOP_COLOR_GREEN_BLUE(head), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_RASTER_SIZE(head), (v_total << 16) | h_total);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_RASTER_SYNC_END(head), (sync_end_y << 16) | sync_end_x);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_RASTER_BLANK_END(head), (blank_end_y << 16) | blank_end_x);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_RASTER_BLANK_START(head), (blank_start_y << 16) | blank_start_x);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_MIN_FRAME_IDLE(head), (1U << 16) | 2U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_PIXEL_CLOCK_FREQUENCY(head), pclk_lo);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_PIXEL_CLOCK_FREQUENCY_HI(head), pclk_hi);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_PIXEL_CLOCK_CONFIGURATION(head), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_PIXEL_CLOCK_FREQUENCY_MAX(head), pclk_lo);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_PIXEL_CLOCK_FREQUENCY_HI_MAX(head), pclk_hi);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_HDMI_CTRL(head), 0U);

    /* 1:1 viewport & scaler bypass */
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_VIEWPORT_POINT_IN(head), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_VIEWPORT_SIZE_IN(head), (m->height << 16) | m->width);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_VIEWPORT_POINT_OUT_ADJUST(head), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_VIEWPORT_SIZE_OUT(head), (m->height << 16) | m->width);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_MAX_OUTPUT_SCALE_FACTOR(head), (1024U << 16) | 1024U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_CONTROL_OUTPUT_SCALER(head), (1U << 4) | 1U); /* TAPS_2 H & V */
    if (is_ca_or_newer) {
        disp_pb_mthd(&b, NVCA7D_HEAD_SET_RGB2ITP_CONTROL(head), 0U);
        disp_pb_mthd(&b, NVCA7D_HEAD_SET_ITP2RGB_CONTROL(head), 0U);
    }
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_HEAD_USAGE_BOUNDS(head), 4U | (1U << 12)); /* CURSOR_256_W256_H | OUTPUT_SCALER_TAPS_2 */

    /* Postcomp color bypass (no OLUT DMA table needed) */
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_PROCAMP(head), 0U); /* RGB, VESA full range */
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_OCSC0CONTROL(head), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_SURFACE_ADDRESS_HI_OLUT(head), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_SURFACE_ADDRESS_LO_OLUT(head), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_OCSC1CONTROL(head), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_DITHER_CONTROL(head), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_DSC_CONTROL(head), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_DSC_PPS_CONTROL(head), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_SURFACE_ADDRESS_HI_CURSOR(head, 0), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_SURFACE_ADDRESS_LO_CURSOR(head, 0), 0U);

    /* Head control, sync polarity, bit depth, display ID & SOR attach */
    uint32_t bpp_code = out->hdr10_supported ? 5U /* BPP_30_444 */ : 4U /* BPP_24_444 */;
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_CONTROL(head), 0U); /* PROGRESSIVE */
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_LOCK_CHAIN(head), 0U);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_CONTROL_OUTPUT_RESOURCE(head),
                 ((m->h_sync_neg ? 1U : 0U) << 2) |
                 ((m->v_sync_neg ? 1U : 0U) << 3) |
                 (bpp_code << 4) |
                 (0x3FU << 26)); /* EXT_PACKET_WIN_NONE */
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_DISPLAY_ID(head, 0), display_id);
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_STALL_LOCK(head), (1U << 12)); /* LINE_LOCK, ENABLE_FALSE */
    disp_pb_mthd(&b, NVCA7D_HEAD_SET_DISPLAY_RATE(head), 0U);       /* CONTINUOUS */
    disp_pb_mthd(&b, NVCA7D_SOR_SET_CONTROL(or_index),
                 (1U << head) | ((or_protocol & 0xFU) << 8));

    disp_emit_core_notify_update(disp, &b);
    disp_pb_kickoff(&b);

    rc = disp_core_wait_and_disarm(disp, 2000000000ULL);
    if (rc != 0) return rc;

    NVGPUDispHeadState *hs = &disp->heads[head];
    hs->active           = true;
    hs->first_flip_done  = false;
    hs->cursor_vram_pa   = 0ULL;
    hs->display_id       = display_id;
    hs->mode_index       = mode_index;
    hs->or_index         = or_index;
    hs->or_protocol      = or_protocol;
    hs->vfp              = (v_total > blank_start_y) ? (v_total - blank_start_y) : 0U;
    hs->mode             = *m;
#ifndef NVGPU_DISP_MOCK
    disp_start_audio(disp, head, out);
#endif
    return 0;
}

/* =========================================================================
 * Window (*7E) Scanout Flips & 64-bit Hardware Flip Fences
 * ========================================================================= */
static uint32_t disp_hw_format(uint32_t fmt) {
    switch (fmt) {
    case NVGPU_DISP_FMT_B8G8R8A8:            return NVCA7E_FMT_A8R8G8B8;
    case NVGPU_DISP_FMT_R8G8B8A8:            return NVCA7E_FMT_A8B8G8R8;
    case NVGPU_DISP_FMT_A2B10G10R10:         return NVCA7E_FMT_A2B10G10R10;
    case NVGPU_DISP_FMT_R16G16B16A16_SFLOAT: return NVCA7E_FMT_RF16_GF16_BF16_AF16;
    default:                                 return 0U;
    }
}

int nvgpu_disp_flip(NVGPUDisplay *disp, const NVGPUDisplayFlipParams *flip, uint64_t *out_flip_seq) {
    if (!disp || !flip || !flip->display_id || !flip->vram_pa ||
        !flip->width || !flip->height || !flip->stride_bytes)
        return -EINVAL;
    if ((flip->vram_pa & 0xFU) != 0 || (flip->stride_bytes & 63U) != 0)
        return -EINVAL;
    if (flip->acq_sem_iova && (flip->acq_sem_iova & 0xFU) != 0)
        return -EINVAL;

    uint32_t hw_fmt = disp_hw_format(flip->format);
    if (!hw_fmt) return -EINVAL;

    const NVGPUDisplayOutput *out = connected_output(disp, flip->display_id);
    if (!out) return -ENODEV;
    if (!disp->h_disp) return -ENOTSUP;

    int head_i = find_head_for_display(disp, flip->display_id);
    if (head_i < 0 ||
        disp->heads[head_i].mode.width != flip->width ||
        disp->heads[head_i].mode.height != flip->height) {
        uint32_t mode_idx = flip->mode_index;
        if (mode_idx >= out->num_modes ||
            out->modes[mode_idx].width != flip->width ||
            out->modes[mode_idx].height != flip->height) {
            for (uint32_t i = 0; i < out->num_modes; i++) {
                if (out->modes[i].width == flip->width && out->modes[i].height == flip->height) {
                    mode_idx = i;
                    break;
                }
            }
        }
        int rc = nvgpu_disp_modeset(disp, flip->display_id, mode_idx);
        if (rc != 0) return rc;
        head_i = find_head_for_display(disp, flip->display_id);
        if (head_i < 0) return -EIO;
    }

    uint32_t head = (uint32_t)head_i;
    NVGPUDispHeadState *hs = &disp->heads[head];
    int rc = disp_ensure_win_chan(disp, head);
    if (rc != 0) return rc;

    uint64_t seq = ++hs->submitted_flip_seq;
    volatile uint32_t *wnotif = disp_win_notif_ptr(disp, head);
    __atomic_store_n((uint32_t *)wnotif, 0U, __ATOMIC_RELEASE);
    uint64_t notif_iova   = disp->notif_dma.segments[0].iova + NVGPU_DISP_WIN_NOTIF_OFF(head);
    uint64_t rel_sem_iova = disp->notif_dma.segments[0].iova + NVGPU_DISP_WIN_REL_SEM_OFF(head);

    const uint32_t est_mthds = hs->first_flip_done ? 36U : 64U;
    DispPbBatch b;
    rc = disp_pb_begin(disp, false, head, 1U + est_mthds * 2U, &b);
    if (rc != 0) return rc;

    disp_pb_mthd(&b, NVCA7E_SET_SCAN_DIRECTION, 0U); /* FROM_TOP | FROM_LEFT */

    /* Window completion notifier */
    disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_HI_NOTIFIER, (uint32_t)(notif_iova >> 32));
    disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_LO_NOTIFIER,
                 ((uint32_t)notif_iova & ~0xFU) | (3U << 2) | 1U);
    disp_pb_mthd(&b, NVCA7E_SET_NOTIFIER_CONTROL, 0U); /* MODE_WRITE */

    /* Present control (IMMEDIATE tearing vs NON_TEARING vsync) */
    uint32_t present_ctrl = flip->tearing_immediate
        ? ((1U << 4) | 0U)  /* BEGIN_MODE_IMMEDIATE, minPresentInterval=0 */
        : ((0U << 4) | 1U); /* BEGIN_MODE_NON_TEARING, minPresentInterval=1 */
    disp_pb_mthd(&b, NVCA7E_SET_PRESENT_CONTROL, present_ctrl);

    /* Primary ISO surface (pure physical GDDR7 VRAM) */
    uint32_t iso_lo = ((uint32_t)flip->vram_pa & ~0xFU) |
                      (1U << 2) | /* TARGET_PHYSICAL_NVM */
                      ((flip->is_block_linear ? 1U : 0U) << 1) |
                      1U;         /* ENABLE */
    disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_HI_ISO(0), (uint32_t)(flip->vram_pa >> 32));
    disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_LO_ISO(0), iso_lo);

    if (!hs->first_flip_done) {
        for (uint32_t idx = 1; idx < 6; idx++) {
            disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_HI_ISO(idx), 0U);
            disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_LO_ISO(idx), 0U);
        }
    }

    /* Geometry & storage (C9/CA encode BLOCKLINEAR/PITCH in LO_ISO bit 1, not SET_STORAGE) */
    disp_pb_mthd(&b, NVCA7E_SET_POINT_IN(0), 0U);
    disp_pb_mthd(&b, NVCA7E_SET_SIZE, (flip->height << 16) | flip->width);
    disp_pb_mthd(&b, NVCA7E_SET_SIZE_IN, (flip->height << 16) | flip->width);
    disp_pb_mthd(&b, NVCA7E_SET_SIZE_OUT, (flip->height << 16) | flip->width);
    disp_pb_mthd(&b, NVCA7E_SET_STORAGE,
                 flip->is_block_linear ? (uint32_t)(flip->log2_gobs_per_block_y & 0xFU) : 0U);
    disp_pb_mthd(&b, NVCA7E_SET_PLANAR_STORAGE(0), (flip->stride_bytes >> 6) & 0x1FFFU);
    if (!hs->first_flip_done) {
        disp_pb_mthd(&b, NVCA7E_SET_PLANAR_STORAGE(1), 0U);
        disp_pb_mthd(&b, NVCA7E_SET_PLANAR_STORAGE(2), 0U);
    }
    disp_pb_mthd(&b, NVCA7E_SET_PARAMS, hw_fmt);
    disp_pb_mthd(&b, NVCA7E_SET_CONTROL_INPUT_SCALER, (1U << 4) | 1U); /* TAPS_2 H & V */

    if (!hs->first_flip_done) {
        /* Identity S5.16 FMT matrix (C00=C11=C22=1.0) + precomp/composition bypass */
        for (uint32_t r = 0; r < 3; r++) {
            for (uint32_t c = 0; c < 4; c++) {
                uint32_t mthd = NVCA7E_SET_FMT_COEFFICIENT_C00 + (r * 4U + c) * 4U;
                disp_pb_mthd(&b, mthd, (r == c) ? 0x00010000U : 0U);
            }
        }
        disp_pb_mthd(&b, NVCA7E_SET_CSC00CONTROL, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_CSC0LUT_CONTROL, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_CSC01CONTROL, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_CSC10CONTROL, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_CSC1LUT_CONTROL, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_CSC11CONTROL, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_HI_ILUT, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_LO_ILUT, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_HI_TMO_LUT, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_LO_TMO_LUT, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_COMPOSITION_CONTROL, (1U << 16)); /* BYPASS_ENABLE */
    }

    /* 64-bit Hardware Acquire Semaphore (zero-CPU-stall GPU render -> Display wait) */
    if (flip->acq_sem_iova) {
        disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_HI_ACQ_SEMAPHORE, (uint32_t)(flip->acq_sem_iova >> 32));
        disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_LO_ACQ_SEMAPHORE,
                     ((uint32_t)flip->acq_sem_iova & ~0xFU) | (3U << 2) | 1U);
        disp_pb_mthd(&b, NVCA7E_SET_ACQ_SEMAPHORE_CONTROL,
                     (1U << 15) | (1U << 12)); /* PAYLOAD_64BIT | ACQ_MODE_CGEQ */
        disp_pb_mthd(&b, NVCA7E_SET_ACQ_SEMAPHORE_VALUE_HI, (uint32_t)(flip->acq_sem_val >> 32));
        disp_pb_mthd(&b, NVCA7E_SET_ACQ_SEMAPHORE_VALUE, (uint32_t)(flip->acq_sem_val & 0xFFFFFFFFULL));
    } else {
        disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_HI_ACQ_SEMAPHORE, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_LO_ACQ_SEMAPHORE, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_ACQ_SEMAPHORE_CONTROL, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_ACQ_SEMAPHORE_VALUE_HI, 0U);
        disp_pb_mthd(&b, NVCA7E_SET_ACQ_SEMAPHORE_VALUE, 0U);
    }

    /* 64-bit Hardware Release Semaphore (flip completion fence) */
    disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_HI_SEMAPHORE, (uint32_t)(rel_sem_iova >> 32));
    disp_pb_mthd(&b, NVCA7E_SET_SURFACE_ADDRESS_LO_SEMAPHORE,
                 ((uint32_t)rel_sem_iova & ~0xFU) | (3U << 2) | 1U);
    disp_pb_mthd(&b, NVCA7E_SET_SEMAPHORE_CONTROL,
                 (1U << 15) | (1U << 11)); /* PAYLOAD_64BIT | REL_MODE_WRITE | SKIP_ACQ_TRUE */
    disp_pb_mthd(&b, NVCA7E_SET_SEMAPHORE_RELEASE_HI, (uint32_t)(seq >> 32));
    disp_pb_mthd(&b, NVCA7E_SET_SEMAPHORE_RELEASE, (uint32_t)(seq & 0xFFFFFFFFULL));

    disp_pb_mthd(&b, NVCA7E_SET_INTERLOCK_FLAGS, 0U);
    disp_pb_mthd(&b, NVCA7E_SET_WINDOW_INTERLOCK_FLAGS, 0U);
    disp_pb_mthd(&b, NVCA7E_UPDATE, 1U); /* RELEASE_ELV_TRUE */

    disp_pb_kickoff(&b);
    hs->first_flip_done = true;

    if (out_flip_seq) *out_flip_seq = seq;
    return 0;
}

uint64_t nvgpu_disp_get_completed_flip(NVGPUDisplay *disp, uint32_t display_id) {
    if (!disp || !disp->notif_ready) return 0ULL;
    int head_i = find_head_for_display(disp, display_id);
    if (head_i < 0) return 0ULL;
    return __atomic_load_n((uint64_t *)disp_win_rel_sem_ptr(disp, (uint32_t)head_i), __ATOMIC_ACQUIRE);
}

int nvgpu_disp_wait_flip(NVGPUDisplay *disp, uint32_t display_id,
                         uint64_t flip_seq, uint64_t timeout_ns) {
    if (flip_seq == 0ULL) return 0;
    if (!disp || !disp->notif_ready) return -ENODEV;
    int head_i = find_head_for_display(disp, display_id);
    if (head_i < 0) return -ENODEV;

    volatile uint64_t *rel = disp_win_rel_sem_ptr(disp, (uint32_t)head_i);
    if (__atomic_load_n((uint64_t *)rel, __ATOMIC_ACQUIRE) >= flip_seq) return 0;
    if (timeout_ns == 0ULL) return -EBUSY;

    uint64_t start = disp_now_ns();
    for (;;) {
        if (__atomic_load_n((uint64_t *)rel, __ATOMIC_ACQUIRE) >= flip_seq) return 0;
        if (timeout_ns != UINT64_MAX && (disp_now_ns() - start) >= timeout_ns)
            return -ETIMEDOUT;
        disp_sleep_us(50);
    }
}

int nvgpu_disp_scanout_vram(NVGPUDisplay *disp, uint32_t display_id,
                            uint64_t vram_pa, uint32_t width, uint32_t height,
                            uint32_t stride_bytes) {
    if (!disp || !display_id || !vram_pa || !width || !height || !stride_bytes)
        return -EINVAL;
    if (!connected_output(disp, display_id)) return -ENODEV;
    if (!disp->h_disp) return -ENOTSUP;
    if ((stride_bytes & 63U) != 0) return -EINVAL;

    NVGPUDisplayFlipParams fp;
    memset(&fp, 0, sizeof(fp));
    fp.display_id   = display_id;
    fp.mode_index   = 0U;
    fp.vram_pa      = vram_pa;
    fp.width        = width;
    fp.height       = height;
    fp.stride_bytes = stride_bytes;
    fp.format       = NVGPU_DISP_FMT_B8G8R8A8;

    uint64_t seq = 0;
    int rc = nvgpu_disp_flip(disp, &fp, &seq);
    if (rc != 0) return rc;
    return nvgpu_disp_wait_flip(disp, display_id, seq, 2000000000ULL);
}

/* =========================================================================
 * VRR (DisplayPort Adaptive-Sync & HDMI 2.1 VTEM)
 * ========================================================================= */
static uint16_t cie_to_u16_le(float v) {
    if (v < 0.0f) v = 0.0f;
    if (v > 1.0f) v = 1.0f;
    return (uint16_t)(v * 50000.0f + 0.5f);
}

static uint8_t infoframe_checksum(const uint8_t *pkt, size_t len) {
    uint32_t sum = 0;
    for (size_t i = 0; i < len; i++) sum += pkt[i];
    return (uint8_t)((256U - (sum & 0xFFU)) & 0xFFU);
}

static int disp_dp_vrr_stage(NVGPURm *rm, uint32_t h_disp_common,
                             uint32_t display_id, uint32_t cmd) {
    uint32_t st = 0;
    for (int retry = 0; retry < 8; retry++) {
        Nv0073DpEnableVrrParams evrr = {
            .displayId = display_id,
            .cmd = cmd,
        };
        int rc = nvgpu_rm_ctrl(rm, h_disp_common, NV0073_CTRL_CMD_DP_ENABLE_VRR,
                               &evrr, sizeof(evrr), &st);
        if (rc || st) return -EIO;
        if (evrr.result == NV0073_CTRL_DP_CMD_ENABLE_VRR_STATUS_PENDING) {
            disp_sleep_us(1000);
            continue;
        }
        return evrr.result == 0 ? 0 : -EIO;
    }
    return -ETIMEDOUT;
}

static int disp_emit_hdmi_vtem(NVGPUDisplay *disp, uint32_t head, bool enable,
                               const NVGPUDisplayMode *m, DispPbBatch *b) {
    if (!enable) {
        disp_pb_mthd(b, NVCA7D_HEAD_SET_INFOFRAME_CTRL(head), 0U);
        return 0;
    }
    uint32_t base_vfront = (m->v_sync_offset) & 0xFFU;
    uint32_t base_rr = (m->refresh_mhz + 500U) / 1000U;
    if (base_rr > 1023U) base_rr = 1023U;

    /* CTA-861-H VTEM EMP header: HB0=0x7F (EMP), HB1=0xC0 (First|Last) */
    uint32_t ctrl = 0x02U /* MODE_EMP_OTHERS */ |
                    (0U << 12) /* EVERY_FRAME */ |
                    (1U << 4)  /* LOCATION_VSYNC */ |
                    (0U << 14); /* MTD_STATE_CTRL_ACTIVE */
    uint32_t hdr = 0x7FU | (0xC0U << 8);
    /* PB0=0x84 (New=1|VFR=1), PB2=0x01 (DS_Type=1), PB4=0x04 (Length=4), PB6=0x01 (VRR_EN=1) */
    uint32_t data0 = 0x84U | (0x01U << 16);
    uint32_t data1 = 0x04U | (0x00U << 8) | (0x01U << 16) | (base_vfront << 24);
    uint32_t data2 = (base_rr >> 8) | ((base_rr & 0xFFU) << 8);

    disp_pb_mthd(b, NVCA7D_HEAD_SET_INFOFRAME_CTRL(head), ctrl);
    disp_pb_mthd(b, NVCA7D_HEAD_SET_INFOFRAME_HEADER(head), hdr);
    disp_pb_mthd(b, NVCA7D_HEAD_SET_INFOFRAME_DATA0(head), data0);
    disp_pb_mthd(b, NVCA7D_HEAD_SET_INFOFRAME_DATA0(head) + 4U, data1);
    disp_pb_mthd(b, NVCA7D_HEAD_SET_INFOFRAME_DATA0(head) + 8U, data2);
    for (uint32_t i = 3; i < 8; i++)
        disp_pb_mthd(b, NVCA7D_HEAD_SET_INFOFRAME_DATA0(head) + i * 4U, 0U);
    return 0;
}

static uint32_t disp_compute_max_vblank_ext(const NVGPUDisplayMode *m, uint32_t min_hz) {
    uint32_t h_total = m->width + m->h_blank;
    uint32_t v_total = m->height + m->v_blank;
    if (!h_total || !v_total || !m->pixel_clock_hz || !min_hz) return 0U;
    uint64_t frame_us = ((uint64_t)v_total * (uint64_t)h_total * 1000000ULL) / m->pixel_clock_hz;
    uint64_t max_frame_us = 1000000ULL / (uint64_t)min_hz;
    if (max_frame_us <= frame_us) return 0U;
    uint64_t time_per_line_ns = (frame_us * 1000ULL) / (uint64_t)v_total;
    if (!time_per_line_ns) return 0U;
    return (uint32_t)(((max_frame_us - frame_us) * 1000ULL) / time_per_line_ns);
}

int nvgpu_disp_set_vrr(NVGPUDisplay *disp, const NVGPUDisplayVrrConfig *cfg) {
    if (!disp || !disp->ctx || !disp->h_disp_common || !cfg) return -EINVAL;
    const NVGPUDisplayOutput *out = connected_output(disp, cfg->display_id);
    if (!out) return -ENODEV;

    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm) return -ENODEV;

    int head_i = find_head_for_display(disp, cfg->display_id);
    if (head_i < 0) {
        /* Un-modeset display: keep enable returning -ENOTSUP and disable
         * running the 4-call RM cleanup sequence (preserved mock contract). */
        if (cfg->enable) return -ENOTSUP;
        uint32_t st = 0;
        Nv0073DpEnableVrrParams evrr = {
            .displayId = cfg->display_id,
            .cmd = NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_RESET_MONITOR,
        };
        int rc = nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_ENABLE_VRR,
                               &evrr, sizeof(evrr), &st);
        if (rc || st || evrr.result) return -EIO;
        Nv0073DpSetMsaV2Params msa = { .displayId = cfg->display_id, .bEnableMSA = 1 };
        msa.featureMask.miscMask[1] = (1U << 6);
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_SET_MSA_PROPERTIES_V2,
                          &msa, sizeof(msa), &st) || st) return -EIO;
        Nv0073ConfigVrrPstateSwitchParams ps = { .displayId = cfg->display_id, .bVrrDirty = 1 };
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_CONFIG_VRR_PSTATE_SWITCH,
                          &ps, sizeof(ps), &st) || st) return -EIO;
        Nv0073VrrDisplayInfoParams vinfo = { .displayId = cfg->display_id };
        rc = nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_VRR_DISPLAY_INFO,
                           &vinfo, sizeof(vinfo), &st);
        return !rc && !st ? 0 : -EIO;
    }

    uint32_t head = (uint32_t)head_i;
    NVGPUDispHeadState *hs = &disp->heads[head];
    const bool is_dp = (out->connector_type == 0x45U || out->connector_type == 0x46U);
    uint32_t st = 0;

    if (cfg->enable) {
        if (!disp->h_disp || !out->vrr_capable) return -ENOTSUP;
        uint32_t min_hz = cfg->min_refresh_hz ? cfg->min_refresh_hz
                                              : (out->vrr_min_hz ? out->vrr_min_hz : 48U);
        if (is_dp) {
            Nv0073DpSetMsaV2Params msa = { .displayId = cfg->display_id, .bEnableMSA = 1 };
            msa.featureMask.miscMask[1] = (1U << 6);
            msa.featureValues.misc[1] = (1U << 6);
            if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_SET_MSA_PROPERTIES_V2,
                              &msa, sizeof(msa), &st) || st) return -EIO;
            if (disp_dp_vrr_stage(rm, disp->h_disp_common, cfg->display_id,
                                  NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_DRIVER_BEGIN) != 0 ||
                disp_dp_vrr_stage(rm, disp->h_disp_common, cfg->display_id,
                                  NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_DRIVER_CHALLENGE) != 0 ||
                disp_dp_vrr_stage(rm, disp->h_disp_common, cfg->display_id,
                                  NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_DRIVER_CHECK) != 0)
                return -EIO;
        }

        Nv0073VrrDisplayInfoParams vinfo = { .displayId = cfg->display_id, .bAddition = 1 };
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_VRR_DISPLAY_INFO,
                          &vinfo, sizeof(vinfo), &st) || st) return -EIO;

        Nv0073ConfigVrrPstateSwitchParams ps = {
            .displayId = cfg->display_id,
            .bVrrState = 1,
            .bVrrDirty = 1,
            .bVrrEnabled = 1,
            .maxVblankExtension = disp_compute_max_vblank_ext(&hs->mode, min_hz),
        };
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_CONFIG_VRR_PSTATE_SWITCH,
                          &ps, sizeof(ps), &st) || st) return -EIO;

        Nv0073ArmLwsvParams lwsv = {
            .displayId = cfg->display_id,
            .bArmLWSV = 1,
            .bVrrState = 1,
            .vActive = hs->mode.height,
            .vfp = hs->vfp,
        };
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_ARM_LIGHTWEIGHT_SUPERVISOR,
                          &lwsv, sizeof(lwsv), &st) || st) return -EIO;

        uint32_t timeout_us = min_hz ? (1000000U / min_hz) : 0U;
        if (timeout_us > 0x3FFFFFU) timeout_us = 0x3FFFFFU;

        DispPbBatch b;
        int rc = disp_pb_begin(disp, true, head, 48U, &b);
        if (rc != 0) return rc;
        if (!is_dp) {
            disp_emit_hdmi_vtem(disp, head, true, &hs->mode, &b);
            hs->hdmi_vtem_active = true;
        }
        disp_pb_mthd(&b, NVCA7D_HEAD_SET_STALL_LOCK(head),
                     1U | (1U << 2) | (1U << 12)); /* ENABLE_TRUE | ONE_SHOT | LINE_LOCK */
        disp_pb_mthd(&b, NVCA7D_HEAD_SET_DISPLAY_RATE(head),
                     1U | (timeout_us ? (1U << 2) : 0U) | (timeout_us << 4));
        disp_emit_core_notify_update(disp, &b);
        disp_pb_kickoff(&b);
        rc = disp_core_wait_and_disarm(disp, 2000000000ULL);
        if (rc != 0) return rc;

        lwsv.bArmLWSV = 0;
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_ARM_LIGHTWEIGHT_SUPERVISOR,
                          &lwsv, sizeof(lwsv), &st) || st) return -EIO;

        hs->vrr_enabled = true;
        hs->vrr_min_hz = min_hz;
        return 0;
    }

    /* Disable VRR on an active modeset head */
    Nv0073ArmLwsvParams lwsv = {
        .displayId = cfg->display_id,
        .bArmLWSV = 1,
        .bVrrState = 0,
        .vActive = hs->mode.height,
        .vfp = hs->vfp,
    };
    (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_ARM_LIGHTWEIGHT_SUPERVISOR,
                        &lwsv, sizeof(lwsv), &st);
    Nv0073ClearElvBlockParams ceb = { .displayId = cfg->display_id };
    (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_CLEAR_ELV_BLOCK,
                        &ceb, sizeof(ceb), &st);

    DispPbBatch b;
    if (disp_pb_begin(disp, true, head, 24U, &b) == 0) {
        if (hs->hdmi_vtem_active) {
            disp_emit_hdmi_vtem(disp, head, false, &hs->mode, &b);
            hs->hdmi_vtem_active = false;
        }
        disp_pb_mthd(&b, NVCA7D_HEAD_SET_STALL_LOCK(head), (1U << 12)); /* ENABLE_FALSE | LINE_LOCK */
        disp_pb_mthd(&b, NVCA7D_HEAD_SET_DISPLAY_RATE(head), 0U);       /* CONTINUOUS */
        disp_emit_core_notify_update(disp, &b);
        disp_pb_kickoff(&b);
        (void)disp_core_wait_and_disarm(disp, 2000000000ULL);
    }

    lwsv.bArmLWSV = 0;
    (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_ARM_LIGHTWEIGHT_SUPERVISOR,
                        &lwsv, sizeof(lwsv), &st);
    if (is_dp) {
        (void)disp_dp_vrr_stage(rm, disp->h_disp_common, cfg->display_id,
                                NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_RESET_MONITOR);
        Nv0073DpSetMsaV2Params msa = { .displayId = cfg->display_id, .bEnableMSA = 1 };
        msa.featureMask.miscMask[1] = (1U << 6);
        (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_SET_MSA_PROPERTIES_V2,
                            &msa, sizeof(msa), &st);
    }
    Nv0073ConfigVrrPstateSwitchParams ps = { .displayId = cfg->display_id, .bVrrDirty = 1 };
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_CONFIG_VRR_PSTATE_SWITCH,
                      &ps, sizeof(ps), &st) || st) return -EIO;
    Nv0073VrrDisplayInfoParams vinfo = { .displayId = cfg->display_id, .bAddition = 0 };
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_VRR_DISPLAY_INFO,
                      &vinfo, sizeof(vinfo), &st) || st) return -EIO;

    hs->vrr_enabled = false;
    hs->vrr_min_hz = 0;
    return 0;
}

int nvgpu_disp_set_hdr10_metadata(NVGPUDisplay *disp, const NVGPUDisplayHdr10Metadata *meta) {
    if (!disp || !disp->ctx || !disp->h_disp_common || !meta) return -EINVAL;
    const NVGPUDisplayOutput *out = connected_output(disp, meta->display_id);
    if (!out) return -ENODEV;
    if (meta->enable && (!out->hdr10_supported || meta->eotf != 2)) return -ENOTSUP;
    if (!isfinite(meta->max_mastering_lum) || !isfinite(meta->min_mastering_lum) ||
        meta->min_mastering_lum < 0 || meta->max_mastering_lum < meta->min_mastering_lum ||
        !isfinite(meta->white_x) || !isfinite(meta->white_y)) return -EINVAL;
    for (int i = 0; i < 3; i++)
        if (!isfinite(meta->primaries_x[i]) || !isfinite(meta->primaries_y[i])) return -EINVAL;
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm) return -ENODEV;
    uint32_t st = 0;

    /* Pack CTA-861.3 Dynamic Range and Mastering (DRM) InfoFrame (type 0x87, ver 0x01, len 26) */
    Nv0073SetOdPacketParams pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.displayId = meta->display_id;
    pkt.transmitControl = meta->enable ? 1U /* ENABLE_YES */ : 0U;
    pkt.packetSize = 30U; /* 3-byte header + checksum + 26-byte payload */
    pkt.aPacket[0] = 0x87U; /* DRM InfoFrame type */
    pkt.aPacket[1] = 0x01U; /* version 1 */
    pkt.aPacket[2] = 26U;   /* payload length */
    pkt.aPacket[4] = (uint8_t)(meta->eotf & 0x07U); /* 2 = SMPTE ST 2084 PQ */
    pkt.aPacket[5] = 0x00U; /* Static Metadata Descriptor Type 1 */

    /* CTA-861.3 order: G, B, R */
    uint16_t gx = cie_to_u16_le(meta->primaries_x[1]), gy = cie_to_u16_le(meta->primaries_y[1]);
    uint16_t bx = cie_to_u16_le(meta->primaries_x[2]), by = cie_to_u16_le(meta->primaries_y[2]);
    uint16_t rx = cie_to_u16_le(meta->primaries_x[0]), ry = cie_to_u16_le(meta->primaries_y[0]);
    uint16_t wx = cie_to_u16_le(meta->white_x),        wy = cie_to_u16_le(meta->white_y);
    uint16_t max_lum = (uint16_t)(meta->max_mastering_lum > 65535.0f ? 65535U : (uint32_t)meta->max_mastering_lum);
    uint16_t min_lum = (uint16_t)(meta->min_mastering_lum * 10000.0f > 65535.0f ? 65535U : (uint32_t)(meta->min_mastering_lum * 10000.0f));

    uint8_t *p = &pkt.aPacket[6];
    p[0]  = (uint8_t)(gx & 0xFFU); p[1]  = (uint8_t)(gx >> 8);
    p[2]  = (uint8_t)(gy & 0xFFU); p[3]  = (uint8_t)(gy >> 8);
    p[4]  = (uint8_t)(bx & 0xFFU); p[5]  = (uint8_t)(bx >> 8);
    p[6]  = (uint8_t)(by & 0xFFU); p[7]  = (uint8_t)(by >> 8);
    p[8]  = (uint8_t)(rx & 0xFFU); p[9]  = (uint8_t)(rx >> 8);
    p[10] = (uint8_t)(ry & 0xFFU); p[11] = (uint8_t)(ry >> 8);
    p[12] = (uint8_t)(wx & 0xFFU); p[13] = (uint8_t)(wx >> 8);
    p[14] = (uint8_t)(wy & 0xFFU); p[15] = (uint8_t)(wy >> 8);
    p[16] = (uint8_t)(max_lum & 0xFFU); p[17] = (uint8_t)(max_lum >> 8);
    p[18] = (uint8_t)(min_lum & 0xFFU); p[19] = (uint8_t)(min_lum >> 8);
    p[20] = (uint8_t)(meta->max_cll & 0xFFU);  p[21] = (uint8_t)(meta->max_cll >> 8);
    p[22] = (uint8_t)(meta->max_fall & 0xFFU); p[23] = (uint8_t)(meta->max_fall >> 8);
    pkt.aPacket[3] = infoframe_checksum(pkt.aPacket, pkt.packetSize);

    int rc = nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET,
                           &pkt, sizeof(pkt), &st);
    if (rc || st) return -EIO;

    Nv0073SetOdPacketCtrlParams ctrl;
    memset(&ctrl, 0, sizeof(ctrl));
    ctrl.displayId = meta->display_id;
    ctrl.type = 0x87U;
    ctrl.transmitControl = meta->enable ? 1U : 0U;
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET_CTRL,
                        &ctrl, sizeof(ctrl), &st) || st) return -EIO;

    if (meta->bt2020) {
        /* AVI InfoFrame (type 0x82, ver 0x02, len 13) signaling BT.2020 RGB colorimetry */
        Nv0073SetOdPacketParams avi;
        memset(&avi, 0, sizeof(avi));
        avi.displayId = meta->display_id;
        avi.transmitControl = meta->enable ? 1U : 0U;
        avi.packetSize = 17U;
        avi.aPacket[0] = 0x82U;
        avi.aPacket[1] = 0x02U;
        avi.aPacket[2] = 13U;
        avi.aPacket[5] = (3U << 6);          /* C1:C0 = Extended Colorimetry */
        avi.aPacket[6] = (6U << 4);          /* EC2:EC0 = BT.2020 RGB/YCbCr */
        avi.aPacket[3] = infoframe_checksum(avi.aPacket, avi.packetSize);
        rc = nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET,
                            &avi, sizeof(avi), &st);
    }

    return !rc && !st ? 0 : -EIO;
}

int nvgpu_disp_set_cursor(NVGPUDisplay *disp, const NVGPUDisplayCursorParams *cursor) {
    if (!disp || !cursor || !cursor->display_id) return -EINVAL;
    int head_i = find_head_for_display(disp, cursor->display_id);
    if (head_i < 0) return -ENODEV;
    uint32_t head = (uint32_t)head_i;
    NVGPUDispHeadState *hs = &disp->heads[head];

    if (cursor->vram_pa && cursor->vram_pa != hs->cursor_vram_pa) {
        if ((cursor->vram_pa & 0xFFFULL) != 0) return -EINVAL;
        DispPbBatch b;
        if (disp_pb_begin(disp, true, head, 24U, &b) == 0) {
            /* ON (1<<31) | 128x128 (2<<8) | A8R8G8B8 premultiplied (0xCF) */
            disp_pb_mthd(&b, NVCA7D_HEAD_SET_CONTROL_CURSOR(head),
                         (1U << 31) | (2U << 8) | 0xCFU);
            disp_pb_mthd(&b, NVCA7D_HEAD_SET_PRESENT_CONTROL_CURSOR(head),
                         0xFFU | (2U << 8) | (7U << 12));
            disp_pb_mthd(&b, NVCA7D_HEAD_SET_SURFACE_ADDRESS_HI_CURSOR(head, 0),
                         (uint32_t)(cursor->vram_pa >> 32));
            disp_pb_mthd(&b, NVCA7D_HEAD_SET_SURFACE_ADDRESS_LO_CURSOR(head, 0),
                         ((uint32_t)cursor->vram_pa & ~0xFU) | (1U << 2) | 1U);
            disp_emit_core_notify_update(disp, &b);
            disp_pb_kickoff(&b);
            if (disp_core_wait_and_disarm(disp, 500000000ULL) == 0) {
                hs->cursor_vram_pa = cursor->vram_pa;
            }
        }
    }

#ifndef NVGPU_DISP_MOCK
    if (disp_ensure_cursor_chan(disp, head) != 0) return -ENOTSUP;
    uint32_t ch_base = NVGPU_DISP_BAR0_CURSOR_BASE(head);
    if ((disp_bar0_rd32(disp, ch_base + 8U) & 0x3FU) < 2U) return -EBUSY;
    int32_t cx = cursor->visible ? cursor->x : 0x7000;
    int32_t cy = cursor->visible ? cursor->y : 0x7000;
    disp_bar0_wr32(disp, ch_base + 0x208U,
                   ((uint32_t)cx & 0xFFFFU) | (((uint32_t)cy & 0xFFFFU) << 16));
    disp_bar0_wr32(disp, ch_base + 0x200U, 1U);
#endif
    return 0;
}

/* =========================================================================
 * DART-Safe Two-Phase Teardown
 * ========================================================================= */
void nvgpu_disp_shutdown_rm(NVGPUDisplay *disp) {
    if (!disp) return;
    NVGPURm *rm = disp->ctx ? nvgpu_ctx_get_rm(disp->ctx) : NULL;
    uint32_t st = 0;

    if (disp->h_core_chan && disp->notif_ready) {
        bool any_active = false;
        for (uint32_t h = 0; h < NVGPU_DISP_MAX_HEADS; h++) {
            if (disp->heads[h].active) {
#ifndef NVGPU_DISP_MOCK
                disp_stop_audio(disp, h);
#endif
                any_active = true;
            }
        }
        if (any_active) {
            DispPbBatch b;
            if (disp_pb_begin(disp, true, 0U, 64U, &b) == 0) {
                const bool is_ca = disp->info.disp_class >= NVCA70_DISPLAY;
                for (uint32_t h = 0; h < NVGPU_DISP_MAX_HEADS; h++) {
                    if (!disp->heads[h].active) continue;
                    disp_pb_mthd(&b, NVCA7D_HEAD_SET_DISPLAY_ID(h, 0), 0U);
                    disp_pb_mthd(&b, NVCA7D_SOR_SET_CONTROL(disp->heads[h].or_index), 0U);
                    disp_pb_mthd(&b, NVCA7D_WINDOW_SET_CONTROL(h * 2U), 0xFU);
                    if (disp->heads[h].cursor_vram_pa) {
                        disp_pb_mthd(&b, NVCA7D_HEAD_SET_CONTROL_CURSOR(h), 0xCFU);
                        disp_pb_mthd(&b, NVCA7D_HEAD_SET_SURFACE_ADDRESS_LO_CURSOR(h, 0), 0U);
                    }
                    if (is_ca) {
                        disp_pb_mthd(&b, NVCA7D_HEAD_SET_TILE_MASK(h), 0U);
                        disp_pb_mthd(&b, NVCA7D_WINDOW_SET_PHYSICAL(h * 2U), 0U);
                    }
                    disp->heads[h].active = false;
                }
                disp_emit_core_notify_update(disp, &b);
                disp_pb_kickoff(&b);
                (void)disp_core_wait_and_disarm(disp, 50000000ULL);
            }
        }
#ifndef NVGPU_DISP_MOCK
        for (uint32_t h = 0; h < NVGPU_DISP_MAX_HEADS; h++) {
            uint32_t infoframe = NVGPU_DISP_BAR0_INFOFRAME(h);
            disp_bar0_wr32(disp, infoframe, disp_bar0_rd32(disp, infoframe) & ~1U);
            disp_dp_end_link(disp, &disp->heads[h]);
        }
#endif
    }

    if (rm && rm->h_device) {
        uint32_t cur_cls  = (disp->info.disp_class & 0xFFF0U) | 0xAU;
        uint32_t win_cls  = (disp->info.disp_class & 0xFFF0U) | 0xEU;
        uint32_t core_cls = (disp->info.disp_class & 0xFFF0U) | 0xDU;
        for (uint32_t h = 0; h < NVGPU_DISP_MAX_HEADS; h++) {
            if (disp->heads[h].h_cursor_chan) {
                nvgpu_rm_free(rm, disp->h_disp, disp->heads[h].h_cursor_chan, &st);
                Nv2080InternalDispChanPushbufferParams pb_p;
                memset(&pb_p, 0, sizeof(pb_p));
                pb_p.hclass = cur_cls;
                pb_p.channelInstance = h;
                pb_p.valid = 0U;
                (void)disp_rm_internal_ctrl(disp, NV2080_CTRL_CMD_INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER,
                                            &pb_p, sizeof(pb_p), &st);
                disp->heads[h].h_cursor_chan = 0;
            }
            if (disp->heads[h].h_win_chan) {
                nvgpu_rm_free(rm, disp->h_disp, disp->heads[h].h_win_chan, &st);
                Nv2080InternalDispChanPushbufferParams pb_p;
                memset(&pb_p, 0, sizeof(pb_p));
                pb_p.hclass = win_cls;
                pb_p.channelInstance = h * 2U;
                pb_p.valid = 0U;
                (void)disp_rm_internal_ctrl(disp, NV2080_CTRL_CMD_INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER,
                                            &pb_p, sizeof(pb_p), &st);
                disp->heads[h].h_win_chan = 0;
            }
        }
        disp->h_win_chan = 0;
        disp->info.win_chan_ready = false;

        if (disp->h_core_chan) {
            nvgpu_rm_free(rm, disp->h_disp, disp->h_core_chan, &st);
            Nv2080InternalDispChanPushbufferParams pb_p;
            memset(&pb_p, 0, sizeof(pb_p));
            pb_p.hclass = core_cls;
            pb_p.channelInstance = 0U;
            pb_p.valid = 0U;
            (void)disp_rm_internal_ctrl(disp, NV2080_CTRL_CMD_INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER,
                                        &pb_p, sizeof(pb_p), &st);
            disp->h_core_chan = 0;
        }
        disp->info.core_chan_ready = false;

        if (disp->h_disp) {
            nvgpu_rm_free(rm, rm->h_device, disp->h_disp, &st);
            disp->h_disp = 0;
        }
        if (disp->h_disp_common) {
            nvgpu_rm_free(rm, rm->h_device, disp->h_disp_common, &st);
            disp->h_disp_common = 0;
        }
#ifndef NVGPU_DISP_MOCK
        if (disp->inst_vram_pa) {
            nvgpu_vram_free_phys(rm, disp->inst_vram_pa, NVGPU_DISP_INST_MEM_BYTES);
            disp->inst_vram_pa = 0ULL;
        }
#endif
    }
}

void nvgpu_disp_free_dma(NVGPUDisplay *disp) {
    if (!disp) return;
    for (uint32_t h = 0; h < NVGPU_DISP_MAX_HEADS; h++) {
        disp_free_dma_page(disp, &disp->heads[h].win_pb);
    }
    disp_free_dma_page(disp, &disp->core_pb);
    if (disp->notif_ready) {
        disp_free_dma_page(disp, &disp->notif_dma);
        disp->notif_ready = false;
    }
}

void nvgpu_disp_destroy(NVGPUDisplay *disp) {
    if (!disp) return;
    nvgpu_disp_shutdown_rm(disp);
    nvgpu_disp_free_dma(disp);
    free(disp);
}
