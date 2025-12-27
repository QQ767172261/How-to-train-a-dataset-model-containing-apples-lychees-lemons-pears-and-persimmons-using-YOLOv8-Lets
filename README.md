苹果荔枝柠檬梨柿子数据集 树上1500张 带标注 voc yolo
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0150765c39ff4ac6aed2b171fb597cf1.jpeg)

都有对应标注，格式V0C (XML)，选配Y0L0(TXT)
都是树_上的，非摆拍水果
分类名: (图片张数， 标注个数)
apple: (299， 1570)
custardapple: (297， 632)
lemon: (300， 1093)
pear: (300， 751)
per S i mmon:
(298， 1330)
总数: (1498， 5376)
总类(nc): 5类
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/044a8bf28a4a4b3ebb284afc26e293bb.jpeg)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bb6be1c3d5b84af2a2138416aadd0ebf.png)
好的，让我们继续详细讨论如何使用YOLOv8训练一个包含苹果、荔枝、柠檬、梨和柿子的数据集的模型。假设你的数据集包含1500张图片，每张图片都带有VOC格式的XML标注文件，并且部分图片可能还带有YOLO格式的TXT标注文件。

### 数据集准备

确保你的数据集按照以下结构组织：
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/36c7690292224301b7d7807f86008308.png)

```
fruit_dataset/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
└── data.yaml
```

### 数据集标注

确保你的数据集已经标注，并且标注文件是YOLO格式的txt文件。每个标注文件包含以下格式：

```
class_id x_center y_center width height
```

例如，一个标注文件可能如下所示：

```
0 0.5 0.5 0.2 0.2  # 苹果
1 0.6 0.6 0.1 0.1  # 荔枝
2 0.7 0.7 0.1 0.1  # 柠檬
3 0.8 0.8 0.1 0.1  # 梨
4 0.9 0.9 0.1 0.1  # 柿子
```

### 数据配置文件 (`data.yaml`)

创建一个`data.yaml`文件，用于配置数据集：

```yaml
train: ./fruit_dataset/images/train
val: ./fruit_dataset/images/val
test: ./fruit_dataset/images/test

nc: 5  # 类别数量（5类）
names: ['apple', 'custardapple', 'lemon', 'pear', 'persimmon']  # 类别名称
```

### 数据预处理

#### 1. 将VOC格式转换为YOLO格式

你可以使用Python脚本将VOC格式的XML标注文件转换为YOLO格式。这里是一个示例脚本：

```python
import os
import xml.etree.ElementTree as ET
import cv2

def convert_xml_to_yolo(xml_file, img_file, output_dir):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    img = cv2.imread(img_file)
    height, width, _ = img.shape
    
    with open(os.path.join(output_dir, os.path.basename(xml_file).replace('.xml', '.txt')), 'w') as f:
        for obj in root.findall('object'):
            cls = obj.find('name').text
            if cls == 'apple':
                cls_id = 0
            elif cls == 'custardapple':
                cls_id = 1
            elif cls == 'lemon':
                cls_id = 2
            elif cls == 'pear':
                cls_id = 3
            elif cls == 'persimmon':
                cls_id = 4
            else:
                continue
            
            xmlbox = obj.find('bndbox')
            x1 = int(xmlbox.find('xmin').text)
            y1 = int(xmlbox.find('ymin').text)
            x2 = int(xmlbox.find('xmax').text)
            y2 = int(xmlbox.find('ymax').text)
            
            x_center = (x1 + x2) / (2 * width)
            y_center = (y1 + y2) / (2 * height)
            w = (x2 - x1) / width
            h = (y2 - y1) / height
            
            f.write(f'{cls_id} {x_center} {y_center} {w} {h}\n')

def prepare_data(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith('.xml'):
            xml_file = os.path.join(input_dir, filename)
            img_file = os.path.join(input_dir, filename.replace('.xml', '.jpg'))
            if os.path.exists(img_file):
                convert_xml_to_yolo(xml_file, img_file, output_dir)

# 示例用法
prepare_data('./raw_data/train', './fruit_dataset/labels/train')
prepare_data('./raw_data/val', './fruit_dataset/labels/val')
prepare_data('./raw_data/test', './fruit_dataset/labels/test')
```

### 安装YOLOv8

确保你已经安装了YOLOv8。你可以使用以下命令安装：

```bash
pip install ultralytics
```

### 训练模型

使用以下命令训练模型：

```bash
python train.py --data ./fruit_dataset/data.yaml --img 640 --batch 16 --epochs 100 --name yolov8_fruit --weights yolov8n.pt
```

### 示例代码

#### 6.1. 数据预处理示例

```python
import os
import shutil

def prepare_data(input_dir, output_dir, split='train'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(input_dir, filename)
            label_path = os.path.join(input_dir, filename.replace('.jpg', '.txt'))
            if os.path.exists(label_path):
                shutil.copy(img_path, os.path.join(output_dir, 'images', split))
                shutil.copy(label_path, os.path.join(output_dir, 'labels', split))

# 示例用法
prepare_data('./raw_data/train', './fruit_dataset', split='train')
prepare_data('./raw_data/val', './fruit_dataset', split='val')
prepare_data('./raw_data/test', './fruit_dataset', split='test')
```

#### 6.2. 训练模型示例

```python
import torch
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')

# 配置数据集
data_yaml_path = './fruit_dataset/data.yaml'

# 训练模型
model.train(data=data_yaml_path, epochs=100, imgsz=640, batch=16, name='yolov8_fruit')
```

### 评估模型

评估训练好的模型：

```bash
python val.py --data ./fruit_dataset/data.yaml --weights runs/train/yolov8_fruit/weights/best.pt
```

### 使用模型进行检测

假设你已经训练好了模型，并且保存了权重文件（例如`best.pt`），你可以使用以下代码进行检测：

```python
import cv2
import torch
from ultralytics import YOLO

# 加载模型
model = YOLO('runs/train/yolov8_fruit/weights/best.pt')

# 加载图片
image_path = 'path_to_your_image.jpg'
image = cv2.imread(image_path)

# 进行检测
results = model(image)

# 显示结果
for result in results:
    boxes = result.boxes
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        label = model.names[int(box.cls[0])]
        cv2.putText(image, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

# 显示图像
cv2.imshow('Detection Result', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0255fe5865dd44cab23a6a7dcf0da40b.png)

### 总结

通过上述步骤，你可以使用YOLOv8训练一个高精度的模型来检测苹果、荔枝、柠檬、梨和柿子。确保数据集标注正确，并且模型训练参数设置合理，可以进一步提高模型的精度。


