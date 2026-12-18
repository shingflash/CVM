/*
 * 星火一号 (STM32F407) 多传感器统一时基流式采集
 *   输出 (uart1 -> ST-Link VCP, 115200 8N1), 纯 ASCII 行, 每条带 ms 时间戳
 *   I,<ms>,<ax>,<ay>,<az>,<gx>,<gy>,<gz>   @100Hz  accel/gyro (LSB: 16384/g, 131/dps)
 *   L,<ms>,<lux_x100>,<ps>                 @10Hz   AP3216C on i2c2
 *   T,<ms>,<temp_x100>,<humi_x100>         @1Hz    AHT20 on i2c3
 *   # 开头为注释/状态行
 */

#include <rtthread.h>
#include <rtdevice.h>
#include <board.h>
#include <stdio.h>
#include "ap3216c.h"
#include "icm20608.h"

#define IMU_PERIOD_MS 10
#define ALS_PERIOD_MS 100
#define TH_PERIOD_MS 1000

/* deterministic LED action channel: 2 bits (red, blue), active low */
#define ACT_PERIOD_MS 300
#define ACT_SEED      0x1234567u
#define PIN_LED_B     GET_PIN(F, 11)
#define PIN_LED_R     GET_PIN(F, 12)
#define LED_ON        (0)
#define LED_OFF       (1)
#define PIN_KEY0      GET_PIN(C, 0)
#define PIN_BEEP      GET_PIN(B, 0)

static rt_mutex_t g_tx;
static rt_tick_t g_t0;
static struct rt_i2c_bus_device *g_i2c3 = RT_NULL;

static void tx_line(const char *s)
{
    rt_mutex_take(g_tx, RT_WAITING_FOREVER);
    rt_kprintf("%s", s);
    rt_mutex_release(g_tx);
}

/* ---- AHT20 raw driver (the aht10 pkg does not wait between trigger and read) ---- */
static rt_err_t aht20_cmd(rt_uint8_t c0, rt_uint8_t c1, rt_uint8_t c2)
{
    rt_uint8_t buf[3] = {c0, c1, c2};
    struct rt_i2c_msg msg;

    msg.addr  = 0x38;
    msg.flags = 0;
    msg.buf   = buf;
    msg.len   = 3;
    return (rt_i2c_transfer(g_i2c3, &msg, 1) == 1) ? RT_EOK : -RT_ERROR;
}

static rt_err_t aht20_read(float *temp, float *humi)
{
    rt_uint8_t buf[6];
    struct rt_i2c_msg msg;
    rt_uint32_t raw_h, raw_t;
    int retry;

    if (aht20_cmd(0xAC, 0x33, 0x00) != RT_EOK)
        return -RT_ERROR;

    rt_thread_mdelay(80);

    for (retry = 0; retry < 5; retry++)
    {
        msg.addr  = 0x38;
        msg.flags = RT_I2C_RD;
        msg.buf   = buf;
        msg.len   = 6;
        if (rt_i2c_transfer(g_i2c3, &msg, 1) != 1)
            return -RT_ERROR;
        if ((buf[0] & 0x80) == 0)
            break;
        rt_thread_mdelay(10);
    }
    if (retry == 5)
        return -RT_ETIMEOUT;

    raw_h = ((rt_uint32_t)buf[1] << 12) | ((rt_uint32_t)buf[2] << 4) | ((rt_uint32_t)buf[3] >> 4);
    raw_t = (((rt_uint32_t)buf[3] & 0x0F) << 16) | ((rt_uint32_t)buf[4] << 8) | buf[5];
    *humi = (float)raw_h * 100.0f / 1048576.0f;
    *temp = (float)raw_t * 200.0f / 1048576.0f - 50.0f;
    return RT_EOK;
}

static void imu_entry(void *arg)
{
    icm20608_device_t dev = (icm20608_device_t)arg;
    char buf[96];
    rt_tick_t next = rt_tick_get();
    int errors = 0;

    while (1)
    {
        rt_int16_t ax, ay, az, gx, gy, gz;
        rt_tick_t t = rt_tick_get();

        if (icm20608_get_accel(dev, &ax, &ay, &az) == RT_EOK &&
            icm20608_get_gyro(dev, &gx, &gy, &gz) == RT_EOK)
        {
            rt_snprintf(buf, sizeof(buf), "I,%u,%d,%d,%d,%d,%d,%d\n",
                        (unsigned)(t - g_t0), ax, ay, az, gx, gy, gz);
            tx_line(buf);
            errors = 0;
        }
        else if (++errors <= 3)
        {
            tx_line("#ERR,IMU\n");
        }

        next += IMU_PERIOD_MS;
        {
            rt_int32_t wait = (rt_int32_t)(next - rt_tick_get());
            if (wait > 0)
                rt_thread_delay((rt_tick_t)wait);
            else if (wait < -20)
                next = rt_tick_get();
        }
    }
}

static void als_entry(void *arg)
{
    ap3216c_device_t dev = (ap3216c_device_t)arg;
    char buf[96];
    rt_tick_t next = rt_tick_get();

    while (1)
    {
        rt_tick_t t = rt_tick_get();
        float lux = ap3216c_read_ambient_light(dev);
        rt_uint16_t ps = ap3216c_read_ps_data(dev);
        int lux100 = (int)(lux * 100.0f + 0.5f);

        rt_snprintf(buf, sizeof(buf), "L,%u,%d,%u\n", (unsigned)(t - g_t0), lux100, (unsigned)ps);
        tx_line(buf);

        next += ALS_PERIOD_MS;
        {
            rt_int32_t wait = (rt_int32_t)(next - rt_tick_get());
            if (wait > 0)
                rt_thread_delay((rt_tick_t)wait);
            else if (wait < -100)
                next = rt_tick_get();
        }
    }
}

static void th_entry(void *arg)
{
    char buf[96];
    rt_tick_t next = rt_tick_get();
    int errors = 0;

    while (1)
    {
        rt_tick_t t = rt_tick_get();
        float temp, humi;

        if (aht20_read(&temp, &humi) == RT_EOK)
        {
            rt_snprintf(buf, sizeof(buf), "T,%u,%d,%d\n", (unsigned)(t - g_t0),
                        (int)(temp * 100.0f), (int)(humi * 100.0f));
            tx_line(buf);
            errors = 0;
        }
        else if (++errors <= 3)
        {
            tx_line("#ERR,AHT20\n");
        }

        next += TH_PERIOD_MS;
        {
            rt_int32_t wait = (rt_int32_t)(next - rt_tick_get());
            if (wait > 0)
                rt_thread_delay((rt_tick_t)wait);
            else if (wait < -200)
                next = rt_tick_get();
        }
    }
}

/* action output: A,<ms>,<red>,<blue> (1 = LED on). Deterministic xorshift32 schedule. */
static void act_entry(void *arg)
{
    char buf[64];
    rt_uint32_t s = ACT_SEED;
    rt_tick_t next = rt_tick_get();
    (void)arg;

    while (1)
    {
        rt_uint8_t r, b;
        rt_tick_t t;

        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        r = (rt_uint8_t)(s & 1u);
        b = (rt_uint8_t)((s >> 1) & 1u);

        rt_pin_write(PIN_LED_R, r ? LED_ON : LED_OFF);
        rt_pin_write(PIN_LED_B, b ? LED_ON : LED_OFF);

        t = rt_tick_get();
        rt_snprintf(buf, sizeof(buf), "A,%u,%u,%u\n",
                    (unsigned)(t - g_t0), (unsigned)r, (unsigned)b);
        tx_line(buf);

        next += ACT_PERIOD_MS;
        {
            rt_int32_t wait = (rt_int32_t)(next - rt_tick_get());
            if (wait > 0)
                rt_thread_delay((rt_tick_t)wait);
            else if (wait < -100)
                next = rt_tick_get();
        }
    }
}

/* manual event marker: KEY0 press -> "K,<ms>,<seq>" + 60ms beep for video sync */
static void key_entry(void *arg)
{
    char buf[64];
    rt_uint32_t seq = 0;
    (void)arg;

    while (1)
    {
        if (rt_pin_read(PIN_KEY0) == PIN_LOW)
        {
            rt_thread_mdelay(20);
            if (rt_pin_read(PIN_KEY0) == PIN_LOW)
            {
                rt_tick_t t = rt_tick_get();

                seq++;
                rt_pin_write(PIN_BEEP, PIN_HIGH);
                rt_snprintf(buf, sizeof(buf), "K,%u,%u\n",
                            (unsigned)(t - g_t0), (unsigned)seq);
                tx_line(buf);
                rt_thread_mdelay(60);
                rt_pin_write(PIN_BEEP, PIN_LOW);
                while (rt_pin_read(PIN_KEY0) == PIN_LOW)
                    rt_thread_mdelay(10);
            }
        }
        rt_thread_mdelay(10);
    }
}

int main(void)
{
    ap3216c_device_t ap = RT_NULL;
    icm20608_device_t icm = RT_NULL;
    rt_thread_t th;

    g_tx = rt_mutex_create("tx", RT_IPC_FLAG_PRIO);
    g_t0 = rt_tick_get();

    rt_pin_mode(PIN_LED_R, PIN_MODE_OUTPUT);
    rt_pin_mode(PIN_LED_B, PIN_MODE_OUTPUT);
    rt_pin_write(PIN_LED_R, LED_OFF);
    rt_pin_write(PIN_LED_B, LED_OFF);
    rt_pin_mode(PIN_KEY0, PIN_MODE_INPUT_PULLUP);
    rt_pin_mode(PIN_BEEP, PIN_MODE_OUTPUT);
    rt_pin_write(PIN_BEEP, PIN_LOW);

    g_i2c3 = rt_i2c_bus_device_find("i2c3");
    if (g_i2c3 != RT_NULL)
    {
        aht20_cmd(0xBE, 0x08, 0x00);   /* AHT20 init */
        rt_thread_mdelay(20);
    }

    rt_thread_mdelay(50);
    ap  = ap3216c_init("i2c2");
    icm = icm20608_init("i2c2");

    tx_line("#SPARK_SENSOR_STREAM v1\n");
    tx_line("#HDR IMU:I,ms,ax,ay,az,gx,gy,gz accel=16384LSB/g gyro=131LSB/dps\n");
    tx_line("#HDR ALS/PS:L,ms,lux*100,ps AHT20:T,ms,tempC*100,humi*100\n");
    tx_line("#HDR ACT:A,ms,red,blue (1=on, 300ms hold, xorshift32 seed=0x1234567)\n");
    tx_line("#HDR KEY:K,ms,seq (KEY0 press -> 60ms beep on PB0 for video sync)\n");
    if (g_i2c3 == RT_NULL) tx_line("#WARN i2c3 not found\n");
    if (ap == RT_NULL)     tx_line("#WARN ap3216c init failed\n");
    if (icm == RT_NULL)    tx_line("#WARN icm20608 init failed\n");

    if (icm != RT_NULL)
    {
        th = rt_thread_create("imu", imu_entry, icm, 1536, 15, 5);
        if (th != RT_NULL) rt_thread_startup(th);
    }
    if (ap != RT_NULL)
    {
        th = rt_thread_create("als", als_entry, ap, 1536, 16, 5);
        if (th != RT_NULL) rt_thread_startup(th);
    }
    if (g_i2c3 != RT_NULL)
    {
        th = rt_thread_create("aht", th_entry, RT_NULL, 1536, 17, 5);
        if (th != RT_NULL) rt_thread_startup(th);
    }
    th = rt_thread_create("act", act_entry, RT_NULL, 1024, 14, 5);
    if (th != RT_NULL) rt_thread_startup(th);
    th = rt_thread_create("key", key_entry, RT_NULL, 1024, 13, 5);
    if (th != RT_NULL) rt_thread_startup(th);

    tx_line("#READY\n");
    return 0;
}
