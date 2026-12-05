# Сквозной проект - чтение данных из S3

## Окружение conda - mlops26:

```bash
conda create -n mlops26 python=3.11 -y
conda activate mlops26
conda install jupyterlab ipykernel pandas boto3 -y
python -m ipykernel install --user --name mlops26
```

## Источник данных:

S3, данные лежат в Яндекс бакете `mlops26-course-bucket` с ключом `prepared/listings.csv`, регион `ru-central1`.
 
Локальный запасной файл - `data/listings.csv` (копия того же снимка данных, не добавляется в Git). 
	
## Запуск Jupyter с ядром Python (mlops26):
	
```bash
conda activate mlops26
jupyter lab
```

Открываем `01_read_data.ipynb` и выбираем ядро Python (mlops26).
