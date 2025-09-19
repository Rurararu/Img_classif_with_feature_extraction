import os.path
import pandas as pd
import pickle
from img2vec_pytorch import Img2Vec
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# prepare date
img2vec = Img2Vec()

data_dir = './dataset'
train_dir =  os.path.join(data_dir,'train')
val_dir = os.path.join(data_dir,'val')

data = {}
for j, dir_ in enumerate([train_dir, val_dir]):
    features = []
    labels = []
    for category in os.listdir(dir_):
        for img_path in os.listdir(os.path.join(dir_, category)):
            img_path_ = os.path.join(dir_, category, img_path)
            img = Image.open(img_path_).convert("RGB")

            img_features = img2vec.get_vec(img)

            features.append(img_features)
            labels.append(category)

    data[['training_data', 'validation_data'][j]] = features
    data[['training_labels', 'validation_labels'][j]] = labels

# print(data.keys())
train_df = pd.DataFrame(data['training_data'])
train_df['label'] = data['training_labels']
train_df.to_csv("train_features.csv", index=False)

# для val
val_df = pd.DataFrame(data['validation_data'])
val_df['label'] = data['validation_labels']
val_df.to_csv("val_features.csv", index=False)

# train model
model = RandomForestClassifier()
model.fit(data['training_data'], data['training_labels'])

# test performance
pred = model.predict(data['validation_data'])

print(classification_report(data['validation_labels'], pred))

# save the model
with open('./model.p', 'wb') as file:
    pickle.dump(model, file)
    file.close()
