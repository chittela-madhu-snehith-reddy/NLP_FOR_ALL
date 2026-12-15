# BAG OF WORDS 
'''# Bag of Words (BoW) Encoding

**Definition:**

Bag of Words (BoW) is a text representation technique used in Natural Language Processing (NLP) to convert text into numerical vectors based on the frequency of words appearing in a sentence or document.

**Working:**
1. Tokenize the given text.
2. Create a vocabulary of unique words.
3. Count the frequency of each vocabulary word in every sentence.
4. Convert each sentence into a numerical vector.

**Example:**

Corpus:
- The food is good.
- The food is bad.

Vocabulary: `[bad, food, good, is, the]`

| Sentence         |     BoW Vector      |
|------------------|---------------------|
| The food is good | [0, 1, 1, 1, 1]     |
| The food is bad  | [1, 1, 0, 1, 1]     |

**Python Implementation:**

```python
from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    "the food is good",
    "the food is bad"
]

cv = CountVectorizer()

encoded = cv.fit_transform(corpus)

print(cv.get_feature_names_out())
print(encoded.toarray())
```

**Advantages:**
- Simple and easy to implement.
- Captures word frequency.
- Useful for text classification.

**Limitations:**
- Does not understand word meanings.
- Does not preserve word order.
- Creates large, sparse vectors for large vocabularies.

**Conclusion:**

BoW converts text into numerical vectors by counting the frequency of vocabulary words in each sentence or document.'''


# let us implement the bag of words 
import numpy as np
import nltk
import sklearn
import re
from nltk import word_tokenize
from nltk import SnowballStemmer
from sklearn.feature_extraction.text import CountVectorizer 

corpus = [
    "Congratulations! You have won a free iPhone. Claim your prize now.",
    "You have won a lottery. Click here to claim your cash prize.",
    "URGENT! Your account has won a free gift. Claim now.",
    "Get a free vacation by clicking this link.",

    "Hey, are you coming to college tomorrow?",
    "Please send me the Python notes.",
    "Let's meet for lunch today.",
    "Your assignment submission is due tomorrow."
]    
# WE ARE GOING TO CLEAN THE CORPUS APPLY THE STEMMING OR LEMMATIZATION
'''THE STEPS INVOLVED ARE :removing the punctuations, lowering the case , and checking and lemmatazing '''
clen_text =[]# REMOVING THE PUNCTUATIONS AND MAKING THE TEXT TO LOWER CASE 
for sent in corpus:
    sent = sent.lower()
    cleaned_text = re.sub(r'[^\w\s]','',sent)
    clen_text.append(cleaned_text)
print(clen_text)
tokenize = []# TOKENIZING THE CLEANED TEXT 
for word in clen_text:
    words = word_tokenize(word)
    tokenize.append(words)
print(tokenize)
# IMPLENENTING THE STEMMING (SNOWBALL STEMMING)
a = SnowballStemmer("english")
stemmed =[]
for sentence in tokenize:
     for word in sentence:
         
        b = a.stem(word)
        stemmed.append(b)
print(stemmed)

cv = CountVectorizer(max_features= 15, binary=True)
x = cv.fit_transform(stemmed).toarray()
print(x)

# THUS THIS WAY WE CAN DO THE BAG OF WORDS VECTORISATION 