import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
dataset = pd.read_csv('salary.csv')
X = dataset.iloc[:, :-1].values
Y = dataset.iloc[:,3].values
imputer = SimpleImputer(missing_values = np.nan, strategy = 'mean') 
imputer = imputer.fit(X[:,1:3])
X[:,1:3] = imputer.transform(X[:,1:3])                   
labelEncoder_X = LabelEncoder()
X[:, 0] = labelEncoder_X.fit_transform(X[:, 0])
ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [0])], remainder='passthrough')
X = np.array(ct.fit_transform(X))
print(X) 
labelEncoder_Y = LabelEncoder()
Y = labelEncoder_Y.fit_transform(Y)                                  
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size =
0.2, random_state = 0)
#from sklearn import preprocessing
#X_train = preprocessing.normalize(X_train, norm='l1')
#X_test = preprocessing.normalize(X_test, norm='l1')
from sklearn.preprocessing import StandardScaler
scale_x = StandardScaler()
X_train = scale_x.fit_transform(X_train)
X_test  = scale_x.transform(X_test)     
