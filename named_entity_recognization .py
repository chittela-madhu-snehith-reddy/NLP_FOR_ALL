## NAMED ENTITY RECOGNITION:
'''entities in a sentence into predefined categories.
In simple words, NER helps a computer identify who, where,
 when and what is being mentioned in a sentence.
 
 
 Consider this sentence:
"Google was founded by Larry Page and Sergey Brin in California in 1998."
NER identifies the entities as follows:
    
Entity                      Category
Google	                    Organization (ORG)
Larry Page	                Person (PERSON)
Sergey Brin	                Person (PERSON)
California	                Location (GPE)
1998	                    Date (DATE)

'''

#let us consider a sentence for the implementation of the nltk entity recognition
sentence = "On 15 December 2026, Sundar Pichai, CEO of Google, visited Hyderabad, India, to announce an investment of ₹5,000 crore at 10:30 AM, creating 25% more jobs."
import nltk
from nltk import word_tokenize
from nltk import pos_tag
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('maxent_ne_chunker_tab')
nltk.download('words')
a = word_tokenize(sentence)
print(a)
#let us take the tag elements 
tag_elements = nltk.pos_tag(a)
for i in tag_elements:
    print(i)# THIS HELPS ON REPRESENTING THE TAGES VERTICALLY IN THE TERMINAL FOR THE BETTER UNDERSTANDING 
b = nltk.ne_chunk(tag_elements).draw
print(b)


