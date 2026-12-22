import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


data = pd.DataFrame({'FYBCA-SEM1':[7.18],
                     'FYBCA-SEM2':[7.09],
                     'SYBCA-SEM3':[8.00],
                     'SYBCA-SEM4':[8.12],
                     'TYBCA-SEM5':[7.64],
                     'TYBCA-SEM6':[8.19]
                       }
                      )
print(data)

x=[[1],[2],[3],[4],[5],[6]]
y=data.iloc[0].values

model=LinearRegression()
model.fit(x,y)

p=model.predict([[7]])
print(f"grautaion: {p[0]}")

plt.plot(x,y,p,color='blue')
plt.title("Student Performance")
plt.xlabel("Semesters")
plt.ylabel("GPA")
plt.show()
