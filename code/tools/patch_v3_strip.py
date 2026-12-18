import io, sys

b = r'D:\RT-ThreadStudio\repo\Local\Board_Support_Packages\STMicroelectronics\STM32F407-RT-SPARK\1.2.0'
proj = b + r'\projects\08_sensor_stream'
wf = r'C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\firmware'

# ---------- rtconfig.h ----------
p = proj + r'\rtconfig.h'
t = open(p, 'r', encoding='utf-8').read()
old = "/* Timing */\n\n/* end of Timing */"
new = """/* Timing */

#define BSP_USING_LED_MATRIX
#define BSP_USING_ONBOARD_LED_MATRIX
#define BSP_USING_EXT_LED_MATRIX
#define BSP_EXT_LED_NUMS 30
#define BSP_USING_NEOPIXEL
/* end of Timing */"""
assert old in t, 'timing anchor not found'
t = t.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(t)
print('rtconfig patched')

# ---------- hal_msp.c ----------
p = proj + r'\board\CubeMX_Config\Src\stm32f4xx_hal_msp.c'
t = open(p, 'r', encoding='utf-8').read()
old = """    __HAL_RCC_GPIOB_CLK_ENABLE();
    /**TIM3 GPIO Configuration
    PB1     ------> TIM3_CH4
    */
    GPIO_InitStruct.Pin = GPIO_PIN_1;
    GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    GPIO_InitStruct.Alternate = GPIO_AF2_TIM3;
    HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);
"""
new = """    __HAL_RCC_GPIOA_CLK_ENABLE();
    __HAL_RCC_GPIOB_CLK_ENABLE();
    __HAL_RCC_GPIOC_CLK_ENABLE();
    /**TIM3 GPIO Configuration
    PA7     ------> TIM3_CH2
    PB1     ------> TIM3_CH4
    PC6     ------> TIM3_CH1
    */
    GPIO_InitStruct.Pin = GPIO_PIN_7;
    GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    GPIO_InitStruct.Alternate = GPIO_AF2_TIM3;
    HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

    GPIO_InitStruct.Pin = GPIO_PIN_1;
    GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    GPIO_InitStruct.Alternate = GPIO_AF2_TIM3;
    HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

    GPIO_InitStruct.Pin = GPIO_PIN_6;
    GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    GPIO_InitStruct.Alternate = GPIO_AF2_TIM3;
    HAL_GPIO_Init(GPIOC, &GPIO_InitStruct);
"""
assert old in t, 'hal_msp anchor not found'
t = t.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(t)
print('hal_msp patched')

# ---------- main.c ----------
p = proj + r'\applications\main.c'
t = open(p, 'r', encoding='utf-8').read()
if 'drv_neo_pixel.h' in t:
    print('main already patched')
    sys.exit(0)

old_inc = '#include "icm20608.h"\n'
new_inc = old_inc + '#include <drv_neo_pixel.h>\n'
assert old_inc in t
t = t.replace(old_inc, new_inc, 1)

old_def = '#define PROTO_SLOTS   12\n'
new_def = old_def + '''#define STRIP_NUMS    (19 + 30)
#define STRIP_PERIOD_MS 3000
#define ST_NUM        10

typedef struct
{
    rt_uint8_t onb, ext;
    rt_uint8_t r, g, b;
} strip_state_t;

static const strip_state_t g_strip_states[ST_NUM] =
{
    {0, 0,   0,   0,   0},  /* 0 off */
    {1, 0,  16,  16,  16},  /* 1 onboard white 16 */
    {1, 0,  64,  64,  64},  /* 2 onboard white 64 */
    {1, 0, 128, 128, 128},  /* 3 onboard white 128 */
    {0, 1,  32,  32,  32},  /* 4 ext white 32 */
    {0, 1,  96,  96,  96},  /* 5 ext white 96 */
    {1, 1,  48,  48,  48},  /* 6 both white 48 */
    {1, 0, 128,   0,   0},  /* 7 onboard red 128 */
    {1, 0,   0, 128,   0},  /* 8 onboard green 128 */
    {1, 0,   0,   0, 128},  /* 9 onboard blue 128 */
};
'''
assert old_def in t
t = t.replace(old_def, new_def, 1)

strip_fn = '''
/* self-driven light stimulus on the WS2812 matrix/strip:
 * S,<ms>,<state>; 9 states cycling every 3s (see g_strip_states). */
static void strip_entry(void *arg)
{
    neo_pixel_ops_t *ops = RT_NULL;
    char buf[80];
    int si = 0;
    rt_tick_t next = rt_tick_get();
    (void)arg;

    neo_pixel_init(&ops, STRIP_NUMS);
    rt_thread_mdelay(10);
    if (ops == RT_NULL)
    {
        tx_line("#WARN strip init failed\\n");
        return;
    }
    while (1)
    {
        const strip_state_t *st = &g_strip_states[si];
        rt_uint16_t n;
        rt_tick_t t;

        for (n = 0; n < STRIP_NUMS; n++)
        {
            rt_bool_t onb = (n < 19) ? RT_TRUE : RT_FALSE;
            if ((onb && st->onb) || (!onb && st->ext))
                ops->setPixelColorRGB(n, st->r, st->g, st->b);
            else
                ops->setPixelColorRGB(n, 0, 0, 0);
        }
        ops->show();
        t = rt_tick_get();
        rt_snprintf(buf, sizeof(buf), "S,%u,%u\\n",
                    (unsigned)(t - g_t0), (unsigned)si);
        tx_line(buf);

        si = (si + 1) % ST_NUM;
        next += STRIP_PERIOD_MS;
        {
            rt_int32_t wait = (rt_int32_t)(next - rt_tick_get());
            if (wait > 0)
                rt_thread_delay((rt_tick_t)wait);
            else if (wait < -100)
                next = rt_tick_get();
        }
    }
}

int main(void)
'''
assert '\nint main(void)\n' in t
t = t.replace('\nint main(void)\n', strip_fn, 1)

old_hdr = '    tx_line("#HDR SEQ:K,ms,seq (KEY0 starts 13 beeps @8s, seq 0..12, PB0 beep)\\n");\n'
new_hdr = old_hdr + '    tx_line("#HDR STRIP:S,ms,state (WS2812 19 onboard + 30 ext, 3s hold, 0 off 1 onbW16 2 onbW64 3 onbW128 4 extW32 5 extW96 6 bothW48 7 onbR 8 onbG 9 onbB)\\n");\n'
assert old_hdr in t
t = t.replace(old_hdr, new_hdr, 1)

old_start = '''    th = rt_thread_create("key", key_entry, RT_NULL, 1024, 13, 5);
    if (th != RT_NULL) rt_thread_startup(th);
'''
new_start = old_start + '''    th = rt_thread_create("strip", strip_entry, RT_NULL, 1024, 18, 5);
    if (th != RT_NULL) rt_thread_startup(th);
'''
assert old_start in t
t = t.replace(old_start, new_start, 1)
open(p, 'w', encoding='utf-8', newline='').write(t)
print('main patched')

# backup
open(wf + r'\main_v3_strip.c', 'w', encoding='utf-8', newline='').write(t)
print('backup written')
