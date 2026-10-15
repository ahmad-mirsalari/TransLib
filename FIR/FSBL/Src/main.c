/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file    UART/UART_Printf/Src/main.c
  * @author  MCD Application Team
  * @brief   This example shows how to retarget the C library printf function
  *          to the UART.
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2024 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include <math.h>
#include <stddef.h>
/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include "arm_math.h"
#include "arm_mve.h"

#include "conv.h"
#include "data.h"
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */

#define TEST_RUNS 50U
#define ENERGY_REPETITIONS    100000U
/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */
/*
 * Energy measurement marker:
 *
 * PE11 is available on Arduino D7,
 * connector CN13 pin 8.
 */
#define ENERGY_MARKER_GPIO_Port GPIOE
#define ENERGY_MARKER_Pin       GPIO_PIN_11

#define ENERGY_MEASUREMENT_START()                 \
    do                                             \
    {                                              \
        ENERGY_MARKER_GPIO_Port->BSRR =            \
            ENERGY_MARKER_Pin;                     \
    } while (0)

#define ENERGY_MEASUREMENT_END()                   \
    do                                             \
    {                                              \
        ENERGY_MARKER_GPIO_Port->BSRR =            \
            ((uint32_t)ENERGY_MARKER_Pin << 16U);  \
    } while (0)
/* USER CODE END PD */
/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

UART_HandleTypeDef huart1;

/* USER CODE BEGIN PV */

/*
 * Input matrices stored as one-dimensional arrays in row-major order.
 *
 * Element (row, column) is accessed as:
 *     matrix[row * number_of_columns + column]
 */

/* Writable runtime copies. */
INP_TYPE Signal_Runtime[LENGTH];
FIL_TYPE Filter_Runtime[ORDER];
OUT_TYPE Output_Runtime[LENGTH - ORDER];


/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_USART1_UART_Init(void);
/* USER CODE BEGIN PFP */
#if defined(__ICCARM__)
__ATTRIBUTES size_t __write(int, const unsigned char *, size_t);
#endif /* __ICCARM__ */

#if defined(__ICCARM__)
/* New definition from EWARM V9, compatible with EWARM8 */
int iar_fputc(int ch);
#define PUTCHAR_PROTOTYPE int iar_fputc(int ch)
#elif defined ( __CC_ARM ) || defined(__ARMCC_VERSION)
/* ARM Compiler 5/6*/
#define PUTCHAR_PROTOTYPE int fputc(int ch, FILE *f)
#elif defined(__GNUC__)
#define PUTCHAR_PROTOTYPE int __io_putchar(int ch)
#endif /* __ICCARM__ */

static void initialize_inputs(void);

static void cycle_counter_initialize(void);
static inline uint32_t cycle_counter_read(void);
/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

static float maximum_absolute_error(
    const OUT_TYPE *actual,
    const OUT_TYPE *reference,
    size_t count)
{
    float maximum_error = 0.0f;

    for (size_t i = 0U; i < count; ++i)
    {
        const float actual_value =
            (float)actual[i];

        const float reference_value =
            (float)reference[i];

        const float error =
            fabsf(actual_value - reference_value);

        if (error > maximum_error)
        {
            maximum_error = error;
        }
    }

    return maximum_error;
}

__attribute__((noinline, noclone))
static void initialize_inputs(void)
{
    for (uint32_t index = 0U; index < LENGTH; index++)
    {
        Signal_Runtime[index] = UnitImpulse[index];
    }

    for (uint32_t index = 0U; index < ORDER; index++)
    {
        Filter_Runtime[index] = Filter0[index];
    }
}

static void print_output(
    const OUT_TYPE *output,
	const OUT_TYPE *reference,
    uint32_t length)
{
    for (uint32_t index = 0U; index < length; index++)
    {
    	const float actual_value =
    	            (float)output[index];

    	        const float reference_value =
    	            (float)reference[index];

    	        const float error =
    	            fabsf(actual_value - reference_value);
        printf(
            "Index %lu: Out = %10.10f, Ref = %10.10f, and error = %10.10f\r\n",
            (unsigned long)index,
            (double)output[index],
			(double)reference[index],
			(double)error);
    }
}

static void cycle_counter_initialize(void)
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;

    DWT->CYCCNT = 0U;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

static uint32_t cycle_counter_read(void)
{
    return DWT->CYCCNT;
}
/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* STM32N6xx HAL library initialization:
       - Systick timer is configured by default as source of time base, but user
         can eventually implement his proper time base source (a general purpose
         timer for example or other time source), keeping in mind that Time base
         duration should be kept 1ms since PPP_TIMEOUT_VALUEs are defined and
         handled in milliseconds basis.
       - Set NVIC Group Priority to 4
       - Low Level Initialization
     */
  /* USER CODE END 1 */

  /* Enable the CPU Cache */

  /* Enable I-Cache---------------------------------------------------------*/
  SCB_EnableICache();

  /* Enable D-Cache---------------------------------------------------------*/
  SCB_EnableDCache();

  /* MCU Configuration--------------------------------------------------------*/
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */
  /* Initialize BSP Led for LED2 */
  BSP_LED_Init(LED2);
  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_USART1_UART_Init();
  /* USER CODE BEGIN 2 */

  /* ============================================================
   * Start
   * ============================================================ */

  printf("\r\nFIR test started\r\n");

  printf(
      "Configuration: signal length = %lu, "
      "filter order = %lu, "
      "output length = %lu\r\n",
      (unsigned long)LENGTH,
      (unsigned long)ORDER,
      (unsigned long)(LENGTH - ORDER));


  /* Initialize inputs */
  initialize_inputs();


  /* Cycle Counter*/
  uint64_t total_cycles = 0U;
  uint32_t min_cycles = UINT32_MAX;
  uint32_t max_cycles = 0U;
  uint32_t end_cycles = 0U;
  cycle_counter_initialize();



  for (uint32_t run = 0; run < TEST_RUNS; run++)
  {

	  /*
	   * Make sure all initialization writes are complete before timing.
	   */
	  __DSB();
	  __ISB();
	  __asm volatile("" ::: "memory");
      uint32_t start = cycle_counter_read();
      __asm volatile("" ::: "memory");


      /*
       * Function under test.
       */
	#ifdef VEC
      convolve_mve(
            Signal_Runtime,
            Filter_Runtime,
            ORDER,
            Output_Runtime,
            LENGTH);

	#else
    convolve_scalar(
        Signal_Runtime,
        Filter_Runtime,
        ORDER,
        Output_Runtime,
        LENGTH);
	#endif



      /*
       * Prevent the compiler and processor from moving output stores beyond
       * the end of the measured interval.
       */
      __asm volatile("" ::: "memory");
      __DSB();
      __ISB();

      end_cycles = cycle_counter_read();
      uint32_t cycles = end_cycles - start;

      total_cycles += cycles;

      if (cycles < min_cycles)
      {
          min_cycles = cycles;
      }

      if (cycles > max_cycles)
      {
          max_cycles = cycles;
      }
  }



  /* ============================================================
   * Verify result
   * ============================================================ */

  print_output(
      Output_Runtime,
	  check,
      LENGTH - ORDER);


  const float max_error =
      maximum_absolute_error(
          Output_Runtime,
          check,
          LENGTH - ORDER);


  printf(
      "Maximum error: %.9g\r\n",
      (double)max_error);

  /* ============================================================
   * Print cycle statistics
   * ============================================================ */

  uint32_t average_cycles =
      (uint32_t)(total_cycles / TEST_RUNS);

  printf("Average cycles: %lu\r\n",
         (unsigned long)average_cycles);

  printf("Minimum cycles: %lu\r\n",
         (unsigned long)min_cycles);

  printf("Maximum cycles: %lu\r\n",
         (unsigned long)max_cycles);


  /* ============================================================
   * Energy benchmark
   * ============================================================ */


  /*
   * Separate energy benchmark.
   */
  /*
   * Wait briefly so the PPK2 trace has a clear idle region
   * before the matrix-multiplication region.
   */
  HAL_Delay(1000);

  /*
   * Ensure the marker is LOW before starting.
   */
  /* Marker must initially be LOW. */
  ENERGY_MEASUREMENT_END();

  /* Give yourself time to start recording. */
  HAL_Delay(3000);

  /* Start marker: D0 becomes HIGH. */
  ENERGY_MEASUREMENT_START();

  for (uint32_t repetition = 0U;
       repetition < ENERGY_REPETITIONS;
       ++repetition)
  {
	#ifdef VEC
	  convolve_mve(
	              Signal_Runtime,
	              Filter_Runtime,
	              ORDER,
	              Output_Runtime,
	              LENGTH);


	#else
	convolve_scalar(
	    Signal_Runtime,
	    Filter_Runtime,
	    ORDER,
	    Output_Runtime,
	    LENGTH);
	#endif
  }

  __DSB();
  __ISB();

  /* End marker: D0 becomes LOW. */
  ENERGY_MEASUREMENT_END();

  /* Prevent optimization. */
  volatile OUT_TYPE result_guard = Output_Runtime[0];
  (void)result_guard;


  /*
   * Leave another visible idle region after the benchmark.
   */
  HAL_Delay(1000);
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
  }
  /* USER CODE END 3 */
}
/* USER CODE BEGIN CLK 1 */
/* USER CODE END CLK 1 */

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Configure the System Power Supply
  */
  if (HAL_PWREx_ConfigSupply(PWR_EXTERNAL_SOURCE_SUPPLY) != HAL_OK)
  {
    Error_Handler();
  }

  /** Configure the main internal regulator output voltage
  */
  if (HAL_PWREx_ControlVoltageScaling(PWR_REGULATOR_VOLTAGE_SCALE1) != HAL_OK)
  {
    Error_Handler();
  }

  /* Enable HSI */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.HSIDiv = RCC_HSI_DIV1;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.PLL1.PLLState = RCC_PLL_NONE;
  RCC_OscInitStruct.PLL2.PLLState = RCC_PLL_NONE;
  RCC_OscInitStruct.PLL3.PLLState = RCC_PLL_NONE;
  RCC_OscInitStruct.PLL4.PLLState = RCC_PLL_NONE;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Get current CPU/System buses clocks configuration and if necessary switch
 to intermediate HSI clock to ensure target clock can be set
  */
  HAL_RCC_GetClockConfig(&RCC_ClkInitStruct);
  if ((RCC_ClkInitStruct.CPUCLKSource == RCC_CPUCLKSOURCE_IC1) ||
     (RCC_ClkInitStruct.SYSCLKSource == RCC_SYSCLKSOURCE_IC2_IC6_IC11))
  {
    RCC_ClkInitStruct.ClockType = (RCC_CLOCKTYPE_CPUCLK | RCC_CLOCKTYPE_SYSCLK);
    RCC_ClkInitStruct.CPUCLKSource = RCC_CPUCLKSOURCE_HSI;
    RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_HSI;
    if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct) != HAL_OK)
    {
      /* Initialization Error */
      Error_Handler();
    }
  }

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_NONE;
  RCC_OscInitStruct.PLL1.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL1.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL1.PLLM = 4;
  RCC_OscInitStruct.PLL1.PLLN = 75;
  RCC_OscInitStruct.PLL1.PLLFractional = 0;
  RCC_OscInitStruct.PLL1.PLLP1 = 1;
  RCC_OscInitStruct.PLL1.PLLP2 = 1;
  RCC_OscInitStruct.PLL2.PLLState = RCC_PLL_NONE;
  RCC_OscInitStruct.PLL3.PLLState = RCC_PLL_NONE;
  RCC_OscInitStruct.PLL4.PLLState = RCC_PLL_NONE;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_CPUCLK|RCC_CLOCKTYPE_HCLK
                              |RCC_CLOCKTYPE_SYSCLK|RCC_CLOCKTYPE_PCLK1
                              |RCC_CLOCKTYPE_PCLK2|RCC_CLOCKTYPE_PCLK5
                              |RCC_CLOCKTYPE_PCLK4;
  RCC_ClkInitStruct.CPUCLKSource = RCC_CPUCLKSOURCE_IC1;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_IC2_IC6_IC11;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_HCLK_DIV4;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_APB1_DIV1;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_APB2_DIV1;
  RCC_ClkInitStruct.APB4CLKDivider = RCC_APB4_DIV1;
  RCC_ClkInitStruct.APB5CLKDivider = RCC_APB5_DIV1;
  RCC_ClkInitStruct.IC1Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
  RCC_ClkInitStruct.IC1Selection.ClockDivider = 2;
  RCC_ClkInitStruct.IC2Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
  RCC_ClkInitStruct.IC2Selection.ClockDivider = 3;
  RCC_ClkInitStruct.IC6Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
  RCC_ClkInitStruct.IC6Selection.ClockDivider = 4;
  RCC_ClkInitStruct.IC11Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
  RCC_ClkInitStruct.IC11Selection.ClockDivider = 3;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief USART1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART1_UART_Init(void)
{

  /* USER CODE BEGIN USART1_Init 0 */

  /* USER CODE END USART1_Init 0 */

  /* USER CODE BEGIN USART1_Init 1 */

  /* USER CODE END USART1_Init 1 */
  huart1.Instance = USART1;
  huart1.Init.BaudRate = 115200;
  huart1.Init.WordLength = UART_WORDLENGTH_8B;
  huart1.Init.StopBits = UART_STOPBITS_1;
  huart1.Init.Parity = UART_PARITY_ODD;
  huart1.Init.Mode = UART_MODE_TX_RX;
  huart1.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart1.Init.OverSampling = UART_OVERSAMPLING_16;
  huart1.Init.OneBitSampling = UART_ONE_BIT_SAMPLE_DISABLE;
  huart1.Init.ClockPrescaler = UART_PRESCALER_DIV1;
  huart1.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
  if (HAL_UART_Init(&huart1) != HAL_OK)
  {
    Error_Handler();
  }
  if (HAL_UARTEx_SetTxFifoThreshold(&huart1, UART_TXFIFO_THRESHOLD_1_8) != HAL_OK)
  {
    Error_Handler();
  }
  if (HAL_UARTEx_SetRxFifoThreshold(&huart1, UART_RXFIFO_THRESHOLD_1_8) != HAL_OK)
  {
    Error_Handler();
  }
  if (HAL_UARTEx_DisableFifoMode(&huart1) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN USART1_Init 2 */

  /* USER CODE END USART1_Init 2 */

}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
    GPIO_InitTypeDef GPIO_InitStruct = {0};

    __HAL_RCC_GPIOE_CLK_ENABLE();

    HAL_GPIO_WritePin(
        ENERGY_MARKER_GPIO_Port,
        ENERGY_MARKER_Pin,
        GPIO_PIN_RESET);

    GPIO_InitStruct.Pin = ENERGY_MARKER_Pin;
    GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;

    HAL_GPIO_Init(
        ENERGY_MARKER_GPIO_Port,
        &GPIO_InitStruct);
}

/* USER CODE BEGIN 4 */
/**
  * @brief  Retargets the C library printf function to the USART.
  * @param  None
  * @retval None
  */
PUTCHAR_PROTOTYPE
{
  /* Place your implementation of fputc here */
  /* e.g. write a character to the USART1 and Loop until the end of transmission */
  HAL_UART_Transmit(&huart1, (uint8_t *)&ch, 1, 0xFFFF);

  return ch;
}

#if defined(__ICCARM__)
size_t __write(int file, unsigned char const *ptr, size_t len)
{
  size_t idx;
  unsigned char const *pdata = ptr;

  for (idx = 0; idx < len; idx++)
  {
    iar_fputc((int)*pdata);
    pdata++;
  }
  return len;
}
#endif /* __ICCARM__ */



/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @param  None
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  /* Turn LED2 on */
  BSP_LED_On(LED2);
  while (1);
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
    ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */

  /* Infinite loop */
  while (1)
  {
  }
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
