# ENCODING 
##ONE HOT ENCODING 
'''# One-Hot Encoding

## What is One-Hot Encoding?

One-Hot Encoding is a technique used in Machine Learning and Natural Language Processing (NLP) to convert categorical data or words into numerical vectors.

Since machine learning models work with numerical data, One-Hot Encoding represents each unique category or word using a binary vector containing only `0`s and `1`s.

## How Does It Work?

1. Identify all unique words in the given text.
2. Assign a unique position to each word.
3. Represent each word using a binary vector.
4. Set the corresponding word's position to `1` and all other positions to `0`.

## Example

Consider the sentence:

`"I love AI"`

Vocabulary:

`["I", "love", "AI"]`

One-Hot Encoded Representation:

| Word  |             One-Hot Vector |
|-------|--------------------------- |
| I     |             [1, 0, 0]      |
| love  |             [0, 1, 0]      |
| AI    |             [0, 0, 1]      |

Each word gets its own unique binary representation if the word is unique only .

Let Us Consider Another Example of the corpus
Corpus : the food is good
         the food is bad 
         i love pizza 
all the unique words are : the | food | is | good | bad | i | love | pizza
                            1  |  1   | 1  |   1  |  1  | 1 |   1  |   1
| Word  |             One-Hot Vector         |                           
| Word  |             One-Hot Vector         |
|-------|----------------------------------- |
| the   |             [1,0,0,0,0,0,0,0]      |
| food  |             [0,1,0,0,0,0,0,0]      |
| Is    |             [0,0,1,0,0,0,0,0]      |
| good  |             [0,0,0,1,0,0,0,0]      |
2nd sentence 
|-------|----------------------------------- |
| the   |             [1,0,0,0,0,0,0,0]      |
| food  |             [0,1,0,0,0,0,0,0]      |
| Is    |             [0,0,1,0,0,0,0,0]      |
| bad   |             [0,0,0,0,1,0,0,0]      |   
Similaraly for the 3rd one                   
one hot encoding representation:

## Python Implementation

```python
from sklearn.preprocessing import OneHotEncoder
import numpy as np

words = np.array(["I", "love", "AI"]).reshape(-1, 1)

encoder = OneHotEncoder(sparse_output=False)

encoded_words = encoder.fit_transform(words)

print(encoded_words)
```

## Advantages

- Converts categorical data into numerical form.
- Simple and easy to understand.
- Does not introduce an artificial ranking between categories.

## Limitations

- Creates high-dimensional vectors when the vocabulary is large.
- Most vector values are zero (sparse representation).
- Does not capture the meaning or relationships between words.

## Conclusion

One-Hot Encoding is a basic technique for converting words or categorical values into numerical representations. Although it is simple, modern NLP applications often use more advanced techniques such as Word Embeddings to capture semantic relationships between words.
'''

# LET US IMPLEMENT THE OHE 
import nltk
import numpy as np
import sklearn
from nltk import word_tokenize
from sklearn.preprocessing import OneHotEncoder
corpus = '''the food is good 
            the food is bad
            i love pizza  '''
token = word_tokenize(corpus.lower())
# print(token)
unq = list(dict.fromkeys(token))
# print(unq)
arr = np.array(unq).reshape(-1,1)
# print(arr)
ohe = OneHotEncoder(sparse_output=False)
encoded = ohe.fit_transform(arr)
for word, vector in zip(unq, encoded):
    print(f"{word} : {vector}")


# THE SPARCE MATRIX MIGHT GENERALLY LEAD TO OVERFITTING OF THE MODEL 
#THUS WE USE THE IMPROVED VERSIONS FOR THE ENCODING OF THE WORDS 
