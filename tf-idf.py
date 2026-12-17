#TF-IDF
'''TF-IDF (TERM FREQUENCY - INVERSE DOCUMENT FREQUENCY)

TF-IDF is a text vectorization technique used in NLP to identify
how important a word is in a particular document compared with
the entire corpus.


1. WHY DO WE NEED TF-IDF?

Suppose we have three documents:

Document 1: I love machine learning.
Document 2: I love deep learning.
Document 3: I love natural language processing.

The words "I" and "love" appear in all three documents.

These words are less useful for identifying what each document
is about.

However, words like "machine", "deep", and "processing" help
distinguish the documents.

TF-IDF gives higher importance to words that appear frequently
in a particular document but less frequently across the corpus.


2. COMPONENTS OF TF-IDF

TF-IDF consists of two components:

A. TERM FREQUENCY (TF)

TF measures how frequently a word appears in a particular document.

Formula:

TF(t,d) = Number of times word t appears in document d
          -----------------------------------------------
                   Total number of words in d

Example:

Document: machine learning is machine learning

Total words = 5
Machine appears 2 times.
Learning appears 2 times.

TF(machine) = 2/5 = 0.4

TF(learning) = 2/5 = 0.4


B. INVERSE DOCUMENT FREQUENCY (IDF)

IDF measures how rare or common a word is across all documents
in a corpus.

Formula:

IDF(t) = log(Total number of documents / Number of documents
              containing the word)

Where:

N = Total number of documents.
DF = Number of documents containing the word.

Example:

Suppose we have 4 documents.

Word        Documents containing the word
machine     1
learning    3
is          4

For machine:

IDF(machine) = log(4/1) = 1.386

For learning:

IDF(learning) = log(4/3) = 0.288

For is:

IDF(is) = log(4/4) = 0

Therefore, machine gets a higher IDF because it appears in
fewer documents.


3. FINAL TF-IDF CALCULATION

We multiply Term Frequency (TF) and Inverse Document Frequency (IDF).

Formula:

TF-IDF = TF x IDF

Example:

TF of machine = 0.4
IDF of machine = 1.386

TF-IDF = 0.4 x 1.386

TF-IDF = 0.5544

This is the TF-IDF score of machine in that document.

IMPORTANT POINTS:

- High TF-IDF: The word is relatively important in that document.
- Low TF-IDF: The word is less useful for distinguishing that document.
- A word appearing in every document gets an IDF of zero
  using this formula.


4. DIFFERENCE BETWEEN BAG OF WORDS AND TF-IDF

BAG OF WORDS:
- Counts word occurrences.
- Uses frequency values.
- Does not consider document rarity.
- Common words can have high counts.

TF-IDF:
- Calculates word importance.
- Uses weighted frequency values.
- Considers document rarity.
- Common words across documents receive lower weights.


5. APPLICATIONS OF TF-IDF

1. Spam email classification.
2. Sentiment analysis.
3. News article classification.
4. Document similarity.
5. Search engines and information retrieval.


6. KEY TAKEAWAY

Bag of Words counts how many times words occur, whereas
TF-IDF calculates how important those words are across
the documents.'''

#LET US IMPLEMENT THE TF IDF VECTORISATION 
#CONSIDER THE SAME CORPUS FILE 
import re
import numpy
import sklearn
import nltk
from nltk import word_tokenize
from nltk import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
snow = SnowballStemmer("english")
with open(r"D:\genai.py\NLP.py\corpus.txt", 'r') as file:
    data = file.read()
datas =[]
corp = [p.strip() for p in data.split("\n") if p.strip()]

# print(data)
#LET US CLEAN THE DATA
for i in corp:
    data = i.lower()
    data = re.sub(r'[^a-zA-Z]', " ", i)
    tokenized_words = word_tokenize(i)
    stem =[]
    for j in tokenized_words:
        stem.append(snow.stem(j))
    new_data =" ".join(stem)
    datas.append(new_data)
    print(new_data)
tv = TfidfVectorizer(max_features=100)
x = tv.fit_transform(datas).toarray()
print(x.shape)
print(x)
# print(type(data))
# THIS IS HOW WE CAN IMPLEMENT THE CODE 
'''LET US UNDERSTAND THIS CODE :
1.WE IMPORTED A TXT FILE CALLED CORPUS WHICH CNTAINS 6 -7 PARAGRAPHS 
2.WITH THE HELP OF LIST COMPHRENSION WE HAVE REMOVED ALL THE UNNSESSARY SPACING BETWEEN PARAGRAPHS AND NAMED IT AS CORP
SO THE TOTAL BECOMES AS 6-7 DIFFERENT PARTS, 
             INTIALLY PYTHON CONSIDERS IT AS A SINGLE DOCUMENT OR PARAGRAPH SO WE DIVIDED IT 
3.WE THEN CLEANED THE DATA,  AS IT IS PRESENT IN THE 'LIST' FORM WE HAVE USED 'FOR LOOP' TO ITERATE OVER ALL THE SENTENCES OR
DOCUMENTS PRESENT IN THE CORP TO CLEAN
4.WE INTITIALLY DEFINED AN EMPTY LIST AND THEN APPENDED THE NEW DATA TO IT
AND WE'VE THE VECTORISATION T THE END   '''