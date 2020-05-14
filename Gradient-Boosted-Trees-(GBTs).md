**Integrantes**
* CASTRO ARENAS FLAVIO DANIEL
* CHAVEZ PEREZ ISAAC
* CORONADO FELIPE DEYANIRA
* DIAZ MARTINEZ RUBEN EMILIO
* DOMINGUEZ TABARDILLO DAVID ALEJANDRO

# Introducción

Cada vez es más común ver algoritmos de aprendizaje automático con la capacidad de predecir, clasificar y recomendar elementos(Machine Learning), basadas en la información previamente aprendida por el algoritmo, un ejemplo de esto; Las recomendaciones que nos da Netflix, Mercado libre en ocasiones a través de anuncios, recopilando información de ti. Existen diversos de algoritmos de como realizar un recabado de información en nuestro caso se explicará mediante Gradient-boosted tree classifier.

#  Gradient-Boosted Trees (GBTs)
Es una técnica de aprendizaje automático utilizada para el análisis de regresión y para problemas de clasificación estadística, que produce un modelo predictivo en forma de un conjunto de modelos de predicción débiles, normalmente árboles de decisión. GBT construye árboles de uno en uno, donde cada árbol nuevo ayuda a corregir los errores cometidos por un árbol previamente entrenado.


# Objetivo
Se utiliza para MODELOS DE PREDICCIÓN cuyo objetivo es “ MEJORAR el rendimiento sobre un algoritmo BASE con esquemas de regularización, amplificando la menor cantidad de errores en un modelo establecido como se muestra en la siguiente imagen.

# Ventajas
Dado que los árboles mejorados se derivan de la optimización de una función objetiva, básicamente GBM se puede utilizar para resolver casi todas las funciones objetivas que podemos escribir en gradiente.
Realiza la optimización en el espacio de funciones (en lugar de en el espacio de parámetros), lo que facilita en gran medida el uso de funciones de pérdida personalizadas.
Potencia predictiva demasiado alta.


#Desventajas
Los GBM son más sensibles al sobreajuste si los datos son ruidosos.
El entrenamiento suele tardar más debido al hecho de que los árboles se construyen secuencialmente.
Los GBM son más difíciles de ajustar qué RF. Generalmente hay tres parámetros: número de árboles, profundidad de árbol y tasa de aprendizaje, y cada árbol construido es generalmente poco profundo.

#Funcionamiento
Forma iterativamente una secuencia de árboles de decisión.
En cada iteración, el algoritmo usa el conjunto actual para predecir la etiqueta de cada instancia de formación y luego compara la predicción con la etiqueta verdadera.

#Ejemplo
Entrenando a un grupo de modelos individuales de forma secuencial. Cada modelo individual aprende de los errores cometidos por el modelo anterior.

# Video Explicativo
Gradient Boost Part 1: Regression Main Ideas | Stat Quest

https://youtu.be/3CC4N4z3GJc 


# Código
````
//Hacemos las importaciones de nuestras liberias a utilizar de ml 
// pipeline para tratar los datos y unirlos 
// GBT para la clasificacion y el modelaje 
// Feature para indexar nuestra data 

import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.classification.{GBTClassificationModel, GBTClassifier}
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.ml.feature.{IndexToString, StringIndexer, VectorIndexer}
// Sesion Spark
import org.apache.spark.sql.SparkSession

import org.apache.log4j._
Logger.getLogger("org").setLevel(Level.ERROR)

// Cargamos nuestro dataset desde mlib 
val data = spark.read.format("libsvm").load("sample_libsvm_data.txt")
data.printSchema()

// Indexamos nuestras etiquetas para trabajarlas
val labelIndexer = new StringIndexer().setInputCol("label").setOutputCol("indexedLabel").fit(data)

//Indetifica automaticamente las categorias y las indexa 
val featureIndexer = new VectorIndexer().setInputCol("features").setOutputCol("indexedFeatures").setMaxCategories(4).fit(data)

// Dividimos nuestro data set en datos de entrenamiento y datos de prueba o testing 
// 70% para entrenamiento y %30 para prueba. 
val Array(trainingData, testData) = data.randomSplit(Array(0.7, 0.3))

// Entrenamos nuestro modelo GBT. 
val gbt = new GBTClassifier().setLabelCol("indexedLabel").setFeaturesCol("indexedFeatures").setMaxIter(10).setFeatureSubsetStrategy("auto")

// Convertimos nuestras etiquetas indexadas en etiquetas originales 
val labelConverter = new IndexToString().setInputCol("prediction").setOutputCol("predictedLabel").setLabels(labelIndexer.labels)

// unimos nuestro modelo gbt nuestros etiquetas indexadas mediante Pipeline 
val pipeline = new Pipeline().setStages(Array(labelIndexer, featureIndexer, gbt, labelConverter))

// Entrenamos nuestro pipeline mediante los datos de entrenamiento y la funcion fit 
val model = pipeline.fit(trainingData)

// Creamos nuestras predicciones transformando nuestra data 
val predictions = model.transform(testData)

// seleccionamos algunas columnas de prueba y las mostramos.
predictions.select("predictedLabel", "label", "features").show(5)

// Seleccionamos nuestras predicciones y etiquetas verdaderas asi como el margen de error obtenido. 
val evaluator = new MulticlassClassificationEvaluator().setLabelCol("indexedLabel").setPredictionCol("prediction").setMetricName("accuracy")

  //Evaluaciones y optenemos el procentaje de las prediccion 
val accuracy = evaluator.evaluate(predictions)
println(s"Test Error = ${1.0 - accuracy}")

// Imprimir resultado de Árboles usando GBTs
val gbtModel = model.stages(2).asInstanceOf[GBTClassificationModel]
println(s"Learned classification GBT model:\n ${gbtModel.toDebugString}")

````


 