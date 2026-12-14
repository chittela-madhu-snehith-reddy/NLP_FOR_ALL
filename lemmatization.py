##Lemmatization:
'''Lemmatization is an NLP technique that converts a word into its base or dictionary form (lemma) by considering
 its meaning and grammatical context.It is similiar to stemming.
Unlike stemming, lemmatization produces a meaningful dictionary word rather than a meaningless word .

Original word:          	Lemma:

playing                 	play

studies	                    study

better	                    good

running	                    run

children	                child

the syntax of the lemmatization is : lemmatize("word.lower()", "pos_tag")
here the pos tags for the words are :
[noun - n; verb -v; adjective-a; adverb - r]
 '''
import nltk
nltk.download('wordnet')
from nltk import WordNetLemmatizer
lemma = WordNetLemmatizer()
list_of_words = ["Eating", "Having", "Eats", "Plays", "Programming", "Writing", "History", "Ssitting"]
for word in list_of_words:
    print(f"the original word is {word}")
    pos = ["a", "v", "n", "r"]
    for ps in pos:
        result = print(f"{ps}------->{lemma.lemmatize(word.lower(),ps)}")

    # Thus this is how we can lemmatize the given words 