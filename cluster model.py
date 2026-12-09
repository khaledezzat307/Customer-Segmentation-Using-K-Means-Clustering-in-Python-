import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from joblib import load,dump
import pandas as pd
import numpy as np
plt.style.use('dark_background')
df=pd.read_csv('final - tefas.csv')
cols=df.columns
cols=list(df.columns)
km=KMeans(random_state=101,n_clusters=4)
scaler=StandardScaler()
x=df.drop(cols[:2], axis=1)
scaled_x=scaler.fit_transform(x)
df['label']=km.fit_predict(scaled_x)


dump(list(x.columns),'cluster-nodel-features.pkl')
dump(km,'kmeans-clustering-model.pkl')
dump(scaler, 'scaler.pkl')


# sns.heatmap(df.groupby('label')[['last year return %', 'net return rate %', 'applied annual management fee %', 'management total annual fund expense ratio %', 'portfolio size change %']].mean(), annot=True, fmt='.2f', cmap='coolwarm')
# plt.savefig('heatmap.png')
plt.show()
# sns.scatterplot(data=df, x='management total annual fund expense ratio %', y='net return rate %', hue='label', size='final portfolio size', alpha=0.85)
# plt.savefig('scatterplot.png')
plt.show()
sns.boxplot(data=df, x='label', y='last year return %')
# plt.savefig('boxplot.png')
plt.show()

