Сгенерировать датасет выполнив src/generate_dataset.py или взять каталог data с ресурса: https://disk.yandex.ru/d/xfgIMS62RLZ-Ow и поместить в корень проекта (рядом с src/) ( каталог должен называться data)
<p>
Собрать контейнер Docker: <code>docker build -t depth-map-project .</code>
<p>
Выполнить создание карты глубины с через docker-контейнер (исходный файл input.png должен находиться в каталоге examples рядом с src/) : <code>docker run --rm -v "%cd%/examples:/app/examples" -v "%cd%/weights:/app/weights" depth-map-project</code>
