# N-GRAMS
'''N-Grams are a technique in NLP used to identify consecutive sequences of words from a given sentence or text.

In simple words, N-Grams divide a sentence into groups of N consecutive words.

Here, N represents the number of consecutive words.
1. Types of N-Grams
There are different types of N-Grams:

1. Unigram (N = 1)
It considers one word at a time.

Sentence:
Natural Language Processing is interesting

Output:
['Natural', 'Language', 'Processing', 'is', 'interesting']

2. Bigram (N = 2)
It considers two consecutive words at a time.

Output:
[    ('Natural', 'Language'),    ('Language', 'Processing'),   
 ('Processing', 'is'),    ('is', 'interesting')]


3. Trigram (N = 3)
It considers three consecutive words at a time.

Output:
[    ('Natural', 'Language', 'Processing'),    ('Language', 'Processing', 'is'), 
   ('Processing', 'is', 'interesting')]

''' 
# IMPLEMENTATION OF THE NGRAMS IN  BAG OF WORDS WITH  HELP OF NLTK AND SKLEARN 
from io import TextIOWrapper

import nltk
import sklearn
import pandas
import re
from nltk import word_tokenize
from nltk import SnowballStemmer
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(max_features=200, binary=True, ngram_range=(1,1))
snow = SnowballStemmer("english")
# LET US CONSIDER A STRING WITH BINARY FUNCTION AND ALSO NON BINARY FUNCTION 
 #STRING WITH BINARY FUNCTION WITH UNI , BI AND TRIGRAMS 
# WE HAD A FILE WITH AROUND 500 REPETATIVE WORDS SO LET US USE PANDAS AND IMPORT THE FILE HERE 
with open(r"D:\genai.py\NLP.py\corpus.txt", "r") as file: 
    data = file.read()
# print(data)
# DATA CONTAINS ALL THE SENTENCES AS A SINGLE STRING, cleaning the data is the next step
new_data = re.sub(r'[^a-zA-z]' , " ", data)
print(new_data)# REMOVED PUNCTUATIONS 
new_data = new_data.lower()#MADE ALL THE WORDS TO LOWER CASE 
tokenized_data = word_tokenize(new_data)
new_t_data = []
for i in tokenized_data:
    new_t_data.append(snow.stem(i))
final_data = " ".join(new_t_data)# AS COUNTVECTORIZER CAN BE ONLY APPLIED ON DOCUMENTS(SENTENCES)
# print(new_t_data), data is fully cleaned and now let us apply this bag of words
a= cv.fit_transform([final_data]).toarray()
b =cv.vocabulary_
print(a)
print(b)

#Similarly implenenting bi_gram and trigrams 
cv1 = CountVectorizer(max_features=200, binary=False, ngram_range=(2,2))
cv2 = CountVectorizer(max_features=200, binary=False, ngram_range=(3,3))
c= cv1.fit_transform([final_data]).toarray()
d =cv2.fit_transform([final_data]).toarray()
print(c)
print(d)
print(cv2.vocabulary_,"\n")
print(cv1.vocabulary_)
# this is how we use uni, bi  and trigrams innlp (n_grams)
