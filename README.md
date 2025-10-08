# Gemma 3 4B Kyrgyz Fine-tuning Project

Проект для тонкой настройки (fine-tuning) модели Gemma 3 4B Instruct на кыргызском языке с использованием DeepSpeed и LoRA.

## 📋 Описание проекта

Этот проект содержит полный пайплайн для обучения модели Gemma 3 4B на кыргызском языке, включая:

- **Fine-tuning** модели Google Gemma 3 4B Instruct
- **DeepSpeed** оптимизация для эффективного обучения
- **LoRA** (Low-Rank Adaptation) для параметрически эффективной настройки
- **Интерактивный чат-бот** на кыргызском языке
- **Автоматизированные скрипты** для обучения и тестирования

## 🚀 Быстрый старт

### 1. Установка зависимостей

```bash
# Установка PyTorch с поддержкой CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Установка основных зависимостей
pip install -r requirements.txt

# Дополнительные утилиты
pip install sentencepiece protobuf psutil
```

### 2. Проверка окружения

```bash
python testing.py
```

Этот скрипт проверит:
- ✅ Версию Python (требуется 3.8+)
- ✅ Установленные пакеты
- ✅ Доступность CUDA
- ✅ Настройку DeepSpeed
- ✅ Наличие датасета
- ✅ Свободное место на диске
- ✅ Доступ к модели

### 3. Подготовка данных

Убедитесь, что файл `combined_dataset.jsonl` находится в корневой директории проекта. Датасет должен содержать диалоги в формате:

```json
{
  "id": 123456,
  "conversations": [
    {"from": "human", "value": "Салам! Сиз кандай жардам бере аласыз?"},
    {"from": "gpt", "value": "Салам! Мен сизге ар кандай суроолорго жооп бере алам."}
  ]
}
```

### 4. Запуск обучения

```bash
# Автоматический запуск с оптимизированными параметрами (рекомендуется)
WANDB_DISABLED=true ./run_gemma3_4b.sh

# Или ручной запуск
WANDB_DISABLED=true deepspeed --num_gpus=1 gemma3_deepspeed_finetune.py \
  --model_name "google/gemma-3-4b-it" \
  --dataset_file "combined_dataset.jsonl" \
  --output_dir "./gemma3-4b-kyrgyz-finetuned" \
  --max_length 2048 \
  --batch_size 4 \
  --epochs 3 \
  --learning_rate 5e-6
```

> **Примечание**: `WANDB_DISABLED=true` отключает Weights & Biases логирование. Если хотите использовать W&B для мониторинга, уберите эту переменную и настройте W&B аккаунт.

### 5. Тестирование модели

```bash
# Интерактивный чат
python gemma3_inference.py --adapter_path ./gemma3-4b-kyrgyz-finetuned --chat

# Тест с примерными промптами
python gemma3_inference.py --adapter_path ./gemma3-4b-kyrgyz-finetuned --test

# Одиночный промпт
python gemma3_inference.py --adapter_path ./gemma3-4b-kyrgyz-finetuned --prompt "Салам!"
```

## 📁 Структура проекта

```
gemma/
├── README.md                           # Этот файл
├── requirements.txt                    # Зависимости Python
├── combined_dataset.jsonl              # Датасет для обучения
├── testing.py                          # Скрипт проверки окружения
├── gemma3_deepspeed_finetune.py        # Основной скрипт обучения
├── gemma3_inference.py                 # Скрипт для инференса
├── run_gemma3_4b.sh                    # Автоматизированный скрипт запуска
├── gemma3_4b_config.json               # Конфигурация DeepSpeed
├── test_gemma3_setup.py                # Дополнительные тесты
└── gemma3-4b-kyrgyz-finetuned/         # Директория с обученной моделью
    ├── deepspeed_config_gemma3.json    # Конфигурация DeepSpeed
    ├── training.log                    # Лог обучения
    ├── system_info.txt                 # Информация о системе
    └── runs/                           # TensorBoard логи
```

## ⚙️ Конфигурация

### Параметры обучения

- **Модель**: `google/gemma-3-4b-it`
- **Размер батча**: 12 (2 per GPU × 6 gradient accumulation)
- **Длина последовательности**: 2048 токенов
- **Эпохи**: 3
- **Learning rate**: 5e-6
- **LoRA rank**: 32
- **LoRA alpha**: 64

### Системные требования

- **GPU**: NVIDIA RTX 5080 или аналогичная (12GB+ VRAM)
- **RAM**: 16GB+ системной памяти
- **Диск**: 20GB+ свободного места
- **CUDA**: 11.8+ или 12.1+
- **Python**: 3.8+

## 🔧 Детальная настройка

### DeepSpeed конфигурация

Проект использует DeepSpeed ZeRO Stage 2 с оптимизациями:

- **ZeRO Stage 2**: Оптимизатор и градиенты распределяются по GPU/CPU
- **BF16**: Смешанная точность для стабильности
- **Activation Checkpointing**: Экономия памяти
- **Gradient Clipping**: Стабилизация обучения

### LoRA настройки

```python
lora_config = LoraConfig(
    r=32,                    # Ранг адаптации
    lora_alpha=64,           # Масштабирующий фактор
    target_modules=[         # Целевые модули
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=0.05,       # Dropout для LoRA
    bias="none",             # Не адаптировать bias
    task_type=TaskType.CAUSAL_LM
)
```

## 📊 Мониторинг обучения

### TensorBoard

```bash
tensorboard --logdir ./gemma3-4b-kyrgyz-finetuned/runs
```

### Weights & Biases (опционально)

Если хотите использовать W&B для мониторинга:

```bash
# Настройте W&B аккаунт
wandb login

# Запустите обучение без WANDB_DISABLED
./run_gemma3_4b.sh
```

### Логи обучения

Основные метрики записываются в `training.log`:
- Loss на каждой итерации
- Learning rate
- GPU utilization
- Memory usage

## 🧪 Тестирование

### Автоматические тесты

```bash
# Проверка окружения
python testing.py

# Дополнительные тесты
python test_gemma3_setup.py
```

### Ручное тестирование

```bash
# Интерактивный режим
python gemma3_inference.py --chat

# Пакетное тестирование
python gemma3_inference.py --test

# Кастомные параметры генерации
python gemma3_inference.py \
  --prompt "Кыргызстандын борбору кайсы шаар?" \
  --temperature 0.7 \
  --max_tokens 200
```

## 🐛 Решение проблем

### Частые ошибки

1. **CUDA out of memory**
   ```bash
   # Уменьшите batch size
   --batch_size 2
   # Или уменьшите max_length
   --max_length 1024
   ```

2. **DeepSpeed не найден**
   ```bash
   pip install deepspeed
   ```

3. **Модель не загружается**
   ```bash
   # Проверьте интернет-соединение
   # Убедитесь в правильности имени модели
   ```

4. **Датасет не найден**
   ```bash
   # Убедитесь, что combined_dataset.jsonl в корне проекта
   ls -la combined_dataset.jsonl
   ```

5. **W&B ошибки**
   ```bash
   # Отключите W&B если не нужен
   WANDB_DISABLED=true ./run_gemma3_4b.sh
   
   # Или настройте W&B аккаунт
   pip install wandb
   wandb login
   ```

### Оптимизация производительности

- **Увеличьте batch size** если есть свободная VRAM
- **Используйте BF16** вместо FP16 для стабильности
- **Настройте gradient accumulation** для эффективного использования GPU
- **Мониторьте GPU utilization** с помощью `nvidia-smi`

## 📈 Результаты

После успешного обучения модель будет способна:

- ✅ Отвечать на вопросы на кыргызском языке
- ✅ Помогать с программированием
- ✅ Объяснять различные темы
- ✅ Поддерживать диалог в естественном стиле

### Примеры использования

```bash
# Программирование
👤 "Python программасын жазуу үчүн кандай кадамдарды аткаруу керек?"
🤖 "Python программасын жазуу үчүн төмөнкү кадамдарды аткарыңыз..."

# Общие знания
👤 "Кыргызстандын борбору кайсы шаар?"
🤖 "Кыргызстандын борбору Бишкек шаары."

# Математика
👤 "Машина үйрөнүү деген эмне?"
🤖 "Машина үйрөнүү - бул компьютердик программалардын..."
```

## 🤝 Вклад в проект

1. Fork репозиторий
2. Создайте feature branch (`git checkout -b feature/amazing-feature`)
3. Commit изменения (`git commit -m 'Add amazing feature'`)
4. Push в branch (`git push origin feature/amazing-feature`)
5. Откройте Pull Request

## 📄 Лицензия

Этот проект использует модель Gemma 3, которая распространяется под лицензией Gemma Terms of Use.

## 🙏 Благодарности

- Google за модель Gemma 3
- Hugging Face за библиотеку Transformers
- Microsoft за DeepSpeed
- Сообщество за датасеты на кыргызском языке

## 📞 Поддержка

Если у вас возникли вопросы или проблемы:

1. Проверьте раздел "Решение проблем" выше
2. Запустите `python testing.py` для диагностики
3. Создайте issue в репозитории с подробным описанием проблемы

---

**Удачного обучения! 🚀**
