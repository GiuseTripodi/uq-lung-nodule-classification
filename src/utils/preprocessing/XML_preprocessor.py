import numpy as np
import os
from xml.etree import ElementTree


def get_category(category_file):
    class_list = []
    with open(category_file, 'r') as f:
        for line in f.readlines():
            class_list.append(line.rstrip('\n'))

    return class_list

"""
This class is used to load and preprocess al the annotations for a specific patient. Staring from the dir
with all the annotations it return a dict: {file_name: image_data}.
Where image_data is: bounding_boxes, one_hot_classes
"""
class XML_preprocessor(object):

    def __init__(self, data_path, normalize=False):
        # Path of the patient annotations dir: .../data/Lung-PET-CT-Dx/Annotation/A0001/
        self.path_prefix = data_path
        self.normalization = normalize
        self.data = dict()
        self._preprocess_XML()

    def _preprocess_XML(self):
        filenames = os.listdir(self.path_prefix)
        for filename in filenames:
            tree = ElementTree.parse(os.path.join(self.path_prefix, filename))
            root = tree.getroot()
            bounding_boxes = []
            size_tree = root.find('size')
            width = float(size_tree.find('width').text)
            height = float(size_tree.find('height').text)
            for object_tree in root.findall('object'):
                for bounding_box in object_tree.iter('bndbox'):
                    if self.normalization:
                        xmin = float(bounding_box.find('xmin').text)/width
                        ymin = float(bounding_box.find('ymin').text)/height
                        xmax = float(bounding_box.find('xmax').text)/width
                        ymax = float(bounding_box.find('ymax').text)/height
                    else:
                        xmin = float(bounding_box.find('xmin').text)
                        ymin = float(bounding_box.find('ymin').text)
                        xmax = float(bounding_box.find('xmax').text)
                        ymax = float(bounding_box.find('ymax').text)
                bounding_box = [xmin,ymin,xmax,ymax]
                bounding_boxes.append(bounding_box)
            # image_name = root.find('filename').text
            image_name = filename
            bounding_boxes = np.asarray(bounding_boxes)
            self.data[image_name[:-4]] = bounding_boxes




## example on how to use it
# import pickle
# saves = XML_preprocessor('VOC2007/Annotations/').saves
# pickle.dump(saves,open('VOC2007.p','wb'))
#
#
#
# Example Output: {'1.3.6.1.4.1.14519.5.2.1.6655.2359.289186849349654450104973032531.xml': array([[293., 318., 348., 384.,   1.,   0.,   0.,   0.]]),
# '1.3.6.1.4.1.14519.5.2.1.6655.2359.218387194706247505045205169130.xml': array([[287., 315., 355., 387.,   1.,   0.,   0.,   0.]]),
# '1.3.6.1.4.1.14519.5.2.1.6655.2359.191468104323452587789797624004.xml': array([[285., 319., 355., 389.,   1.,   0.,   0.,   0.]]), '1.3.6.1.4.1.14519.5.2.1.6655.2359.185555685346057091761687385642.xml': array([[298., 298., 335., 374.,   1.,   0.,   0.,   0.]])}
