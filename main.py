import pandas as pd
from sklearn.cluster import KMeans

Data = pd.read_csv("db.csv")
print(Data)
Data.drop(["Orden","Original Title","Company","Rate","Metascore","Release","Budget","Opening Weekend USA","GrossUSA","Gross Worldwide"], axis = 1, inplace = True)
print(Data)

#--------KMeans-----------
km = KMeans(n_clusters = 3)
clus = km.fit_predict(Data)
print("Este es el cluster generado:")
print(clus)
print("La data con la columna Cluster")
Data["Cluster"] = clus
print(Data)
#-----------------------------------
print("Ahora, si queremos Data con el nombre de las columnas:")
copia = pd.read_csv("db.csv")
Data["Original Title"] = copia["Original Title"]
print(Data)

#esto es una demo waza