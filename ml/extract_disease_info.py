"""
Disease Advisory, Medicine & Multilingual (EN / GU / HI) Knowledge Base Extractor.

Streams paired diagnostic text from `Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified`
for the trained classes in `ml/class_names.json`, extracts visual symptom cues,
merges structured agricultural guidance, medicines + purchase-link metadata, and
Gujarati (`gu`) & Hindi (`hi`) translations, and writes `backend/app/disease_info.json`.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Sequence

from ml.dataset_loader import load_plant_dataset
from ml.preprocess import DEFAULT_CLASS_NAMES_PATH, load_class_mapping

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH: Path = REPO_ROOT / "backend" / "app" / "disease_info.json"
LOW_CONFIDENCE_THRESHOLD: float = 0.70

LOCALIZED_DISCLAIMERS: Dict[str, str] = {
    "en": (
        "AI screening result only — not a confirmed laboratory diagnosis. "
        "Inspect multiple leaves on the plant and consult a local agricultural "
        "extension specialist before applying chemical treatments."
    ),
    "gu": (
        "આ માત્ર AI સ્ક્રીનિંગ પરિણામ છે — પ્રયોગશાળાનું અંતિમ નિદાન નથી. "
        "છોડના અન્ય પાંદડાઓની તપાસ કરો અને કોઈપણ રાસાયણિક દવા છાંટતા પહેલા સ્થાનિક કૃષિ નિષ્ણાતની સલાહ લો."
    ),
    "hi": (
        "यह केवल AI स्क्रीनिंग परिणाम है — प्रयोगशाला की पुष्टि की गई जांच नहीं है। "
        "पौधे की अन्य पत्तियों की जांच करें और कोई भी रासायनिक दवा छिड़कने से पहले स्थानीय कृषि विशेषज्ञ की सलाह लें."
    ),
}

PLANT_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "Grape": {"gu": "દ્રાક્ષ (Grape)", "hi": "अंगूर (Grape)"},
    "Citrus": {"gu": "લીંબુ / સાઇટ્રસ (Citrus)", "hi": "नींबू / सिट्रस (Citrus)"},
    "Corn": {"gu": "મકાઈ (Corn)", "hi": "मक्का (Corn)"},
    "Corn (Maize)": {"gu": "મકાઈ (Corn)", "hi": "मक्का (Corn)"},
    "Tomato": {"gu": "ટામેટા (Tomato)", "hi": "टमाटर (Tomato)"},
    "Peach": {"gu": "પીચ (Peach)", "hi": "आड़ू (Peach)"},
    "Potato": {"gu": "બટાકા (Potato)", "hi": "आलू (Potato)"},
    "Apple": {"gu": "સફરજન (Apple)", "hi": "सेब (Apple)"},
    "Multiple Woody Hosts (Grape, Fruit & Ornamental Trees)": {
        "gu": "દ્રાક્ષ અને ફળઝાડ (Woody Hosts)",
        "hi": "अंगूर एवं फलदार वृक्ष (Woody Hosts)",
    },
    "Plant Leaf (Healthy)": {
        "gu": "તંદુરસ્ત છોડનું પાંદડું",
        "hi": "स्वस्थ पौधे की पत्ती",
    },
}

CURATED_CLASS_METADATA: Dict[str, Dict[str, Any]] = {
    "Black Rot Of Grapes": {
        "plant": "Grape",
        "disease": "Black Rot of Grapes",
        "scientific_name": "Guignardia bidwellii (anamorph: Phyllosticta ampelicida)",
        "status": "Diseased",
        "severity": "High",
        "remedies": {
            "organic": [
                "Apply wettable sulfur or copper-based organic fungicide early in the growing season according to label directions.",
                "Improve canopy airflow via selective shoot thinning and trellis pruning so foliage dries quickly after rain.",
            ],
            "sanitation": [
                "Remove and destroy mummified berries, infected leaves, and lesioned canes during pruning and harvest.",
                "Clear fallen vineyard debris before spring bud break to reduce overwintering spore inoculum.",
            ],
            "chemical": [
                "Consult local viticulture extension guidance for targeted protectant fungicides (e.g., mancozeb or captan) or QoI/DMI rotations during high-risk bloom periods.",
                "Rotate fungicide FRAC groups to prevent resistance development.",
            ],
        },
        "medicines": [
            {
                "name": "Copper Oxychloride 50% WP",
                "active_ingredient": "Copper Oxychloride",
                "category": "Protectant Fungicide",
                "usage_note": "Foliar spray per product label; avoid spraying in extreme midday heat.",
                "search_query": "Copper Oxychloride 50 WP fungicide",
                "translations": {
                    "gu": {
                        "category": "રક્ષણાત્મક ફૂગનાશક",
                        "usage_note": "ઉત્પાદન લેબલ મુજબ પાંદડા પર છંટકાવ કરો; બપોરની તીવ્ર ગરમીમાં છંટકાવ ટાળો.",
                    },
                    "hi": {
                        "category": "सुरक्षात्मक फफूंदनाशक",
                        "usage_note": "उत्पाद लेबल के अनुसार पत्तियों पर छिड़काव करें; तेज दोपहर की धूप में छिड़काव न करें।",
                    },
                },
            },
            {
                "name": "Mancozeb 75% WP",
                "active_ingredient": "Mancozeb",
                "category": "Contact Fungicide",
                "usage_note": "Apply preventively during pre-bloom and early fruit set per extension label.",
                "search_query": "Mancozeb 75 WP fungicide for plants",
                "translations": {
                    "gu": {
                        "category": "સંપર્ક ફૂગનાશક",
                        "usage_note": "ફૂલ આવતા પહેલા અને શરૂઆતના ફળના તબક્કે કૃષિ ભલામણ મુજબ છંટકાવ કરો.",
                    },
                    "hi": {
                        "category": "संपर्क फफूंदनाशक",
                        "usage_note": "फूल आने से पहले और शुरुआती फल अवस्था में लेबल निर्देशानुसार छिड़काव करें।",
                    },
                },
            },
            {
                "name": "Wettable Sulfur 80% WDG",
                "active_ingredient": "Elemental Sulfur",
                "category": "Organic Fungicide",
                "usage_note": "Organic protectant option; do not mix with oil sprays within 14 days.",
                "search_query": "Wettable Sulfur 80 WDG organic fungicide",
                "translations": {
                    "gu": {
                        "category": "જૈવિક ફૂગનાશક",
                        "usage_note": "જૈવિક વિકલ્પ; તેલયુક્ત સ્પ્રે સાથે 14 દિવસની અંદર મિશ્રણ ન કરવું.",
                    },
                    "hi": {
                        "category": "जैविक फफूंदनाशक",
                        "usage_note": "जैविक विकल्प; 14 दिनों के भीतर तेल आधारित स्प्रे के साथ न मिलाएं।",
                    },
                },
            },
        ],
        "translations": {
            "gu": {
                "plant": "દ્રાક્ષ (Grape)",
                "disease": "દ્રાક્ષનો બ્લેક રોટ રોગ (Black Rot)",
                "description": "પાંદડા પર રાખોડી-ભૂરા મધ્યભાગ અને કાળી-ભૂરી કિનારીવાળા ગોળ લાલ-ભૂરા ડાઘ દેખાય છે.",
                "visual_symptoms": [
                    "પાંદડા પર સ્પષ્ટ કિનારીવાળા લાલ-ભૂરા ગોળ ડાઘ.",
                    "ફળ, પાંદડા અને નવી ડાળીઓ પર અસર; સંક્રમિત ફળ સુકાઈને કાળા દાણા જેવા બની જાય છે.",
                ],
                "recommendations": [
                    "[સફાઈ] ચેપગ્રસ્ત પાંદડા, ડાળીઓ અને સુકાયેલા ફળો દૂર કરી નાશ કરો.",
                    "[જૈવિક] વેટેબલ સલ્ફર અથવા કોપર આધારિત જૈવિક ફૂગનાશકનો છંટકાવ કરો અને હવા-ઉજાસ વધારો.",
                    "[રાસાયણિક] કૃષિ નિષ્ણાતની સલાહ મુજબ મેન્કોઝેબ અથવા કોપર ઓક્સીક્લોરાઇડનો ઉપયોગ કરો.",
                ],
            },
            "hi": {
                "plant": "अंगूर (Grape)",
                "disease": "अंगूर का ब्लैक रॉट रोग (Black Rot)",
                "description": "पत्तियों पर भूरे-धूसर केंद्र और काले-भूरे किनारों वाले गोल लाल-भूरे धब्बे दिखाई देते हैं।",
                "visual_symptoms": [
                    "पत्तियों पर स्पष्ट किनारों वाले गोल लाल-भूरे धब्बे।",
                    "फल, पत्तियों और नई टहनियों पर संक्रमण; संक्रमित फल सूखकर सिकुड़ जाते हैं।",
                ],
                "recommendations": [
                    "[स्वच्छता] संक्रमित पत्तियों, टहनियों और सूखे फलों को हटाकर नष्ट करें।",
                    "[जैविक] वेटेबल सल्फर या कॉपर आधारित जैविक फफूंदनाशक का उपयोग करें और हवा का संचार बढ़ाएं।",
                    "[रासायनिक] कृषि विशेषज्ञ की सलाह से मैन्कोज़ेब या कॉपर ऑक्सीक्लोराइड का छिड़काव करें।",
                ],
            },
        },
    },
    "Citrus Greening": {
        "plant": "Citrus",
        "disease": "Citrus Greening (Huanglongbing / HLB)",
        "scientific_name": "Candidatus Liberibacter asiaticus",
        "status": "Diseased",
        "severity": "High",
        "remedies": {
            "organic": [
                "Use horticultural mineral oils or neem/insecticidal soaps to help suppress Asian citrus psyllid nymph populations on new flush.",
                "Support tree vigor with balanced micronutrients (zinc, iron, manganese, boron) to reduce stress symptoms.",
            ],
            "sanitation": [
                "Report suspected Huanglongbing cases to your local agricultural extension office immediately; it is a regulated quarantine disease in many regions.",
                "Remove and safely destroy severely infected trees so they do not serve as inoculum reservoirs, and never propagate budwood from infected trees.",
            ],
            "chemical": [
                "Implement area-wide Asian citrus psyllid vector management using extension-approved systemic or foliar insecticides.",
                "Note that no curative chemical spray eliminates the causal bacterium once a tree is systemically infected.",
            ],
        },
        "medicines": [
            {
                "name": "Neem Oil (Azadirachtin 1500 PPM)",
                "active_ingredient": "Azadirachtin",
                "category": "Botanical Vector Control",
                "usage_note": "Helps suppress Asian citrus psyllid nymphs on tender shoots when applied at dusk.",
                "search_query": "Neem oil Azadirachtin 1500 PPM agriculture",
                "translations": {
                    "gu": {
                        "category": "વાનસ્પતિક કીટ નિયંત્રણ",
                        "usage_note": "નવી કૂંપળો પર સાયલિડ જીવાતના બચ્ચાને નિયંત્રિત કરવા સાંજે છંટકાવ કરો.",
                    },
                    "hi": {
                        "category": "वानस्पतिक कीट नियंत्रण",
                        "usage_note": "नई कोपलों पर सिट्रस सायलिड कीट के नियंत्रण हेतु शाम को छिड़काव करें।",
                    },
                },
            },
            {
                "name": "Chelated Citrus Micronutrient Mix (Zn + Fe + Mn + B)",
                "active_ingredient": "Chelated Zinc, Iron, Manganese, Boron",
                "category": "Nutritional Support",
                "usage_note": "Supports leaf chlorophyll and vigor; does not cure HLB bacteria.",
                "search_query": "Chelated micronutrient foliar spray citrus zinc iron",
                "translations": {
                    "gu": {
                        "category": "પોષક તત્વ સહાય",
                        "usage_note": "પાંદડાની તંદુરસ્તી જાળવવામાં મદદ કરે છે; આ બેક્ટેરિયાનો કાયમી ઈલાજ નથી.",
                    },
                    "hi": {
                        "category": "सूक्ष्म पोषक तत्व सहायता",
                        "usage_note": "पत्तियों की मजबूती बढ़ाने में सहायक; यह जीवाणु रोग का पूर्ण इलाज नहीं है।",
                    },
                },
            },
            {
                "name": "Imidacloprid 17.8% SL (Psyllid Vector Control)",
                "active_ingredient": "Imidacloprid",
                "category": "Systemic Insecticide (Vector)",
                "usage_note": "Use strictly under extension guidance to control psyllid vectors; avoid during bloom.",
                "search_query": "Imidacloprid 17.8 SL insecticide agriculture",
                "translations": {
                    "gu": {
                        "category": "સિસ્ટમિક જંતુનાશક (વાહક નિયંત્રણ)",
                        "usage_note": "માત્ર કૃષિ અધિકારીની સલાહ મુજબ વાહક જીવાત માટે વાપરો; ફૂલ આવતા સમયે ટાળો.",
                    },
                    "hi": {
                        "category": "सिस्टमिक कीटनाशक (वाहक नियंत्रण)",
                        "usage_note": "केवल कृषि सलाह से वाहक कीट नियंत्रण हेतु उपयोग करें; फूल अवस्था में न छिड़कें।",
                    },
                },
            },
        ],
        "translations": {
            "gu": {
                "plant": "લીંબુ / સાઇટ્રસ (Citrus)",
                "disease": "સાઇટ્રસ ગ્રીનિંગ (Huanglongbing / HLB)",
                "description": "પાંદડાની નસો ધીમે ધીમે પીળી પડે છે અને પાંદડા પર અનિયમિત પીળા-લીલા ડાઘ દેખાય છે.",
                "visual_symptoms": [
                    "પાંદડાની નસોનું પીળું પડવું અને અસમાન પીળા-લીલા પટ્ટા (બ્લોચી મોટલિંગ).",
                    "ડાળીઓના ઉપરના ભાગે પીળી કૂંપળો અને નાના, કદરૂપા ફળ.",
                ],
                "recommendations": [
                    "[સફાઈ] શંકાસ્પદ HLB કેસની જાણ તાત્કાલિક સ્થાનિક કૃષિ વિભાગને કરો અને ગંભીર ચેપગ્રસ્ત છોડ દૂર કરો.",
                    "[જૈવિક] વાહક જીવાત (Asian citrus psyllid) રોકવા નીમ ઓઇલ અને સૂક્ષ્મ પોષક તત્વોનો ઉપયોગ કરો.",
                    "[રાસાયણિક] કૃષિ નિષ્ણાતની સલાહ મુજબ વાહક જીવાત નિયંત્રણ કરો; આ રોગનો કોઈ સીધો ઉપચાર નથી.",
                ],
            },
            "hi": {
                "plant": "नींबू / सिट्रस (Citrus)",
                "disease": "सिट्रस ग्रीनिंग (Huanglongbing / HLB)",
                "description": "पत्तियों की नसें धीरे-धीरे पीली पड़ने लगती हैं और पत्तियों पर अनियमित पीले-हरे धब्बे दिखाई देते हैं।",
                "visual_symptoms": [
                    "पत्तियों की नसों का पीला पड़ना और असमान पीले-हरे धब्बे।",
                    "ऊपरी शाखाओं में पीली नई टहनियां और छोटे व टेढ़े-मेढ़े फल।",
                ],
                "recommendations": [
                    "[स्वच्छता] संदिग्ध मामले की सूचना तुरंत कृषि विभाग को दें और गंभीर रूप से संक्रमित पेड़ हटाएं।",
                    "[जैविक] वाहक कीट रोकने के लिए नीम तेल और सूक्ष्म पोषक तत्वों का उपयोग करें।",
                    "[रासायनिक] विशेषज्ञ की सलाह से सायलिड वाहक कीट का नियंत्रण करें; जीवाणु का कोई सीधा इलाज नहीं है।",
                ],
            },
        },
    },
    "Corn Rust": {
        "plant": "Corn (Maize)",
        "disease": "Corn Rust (Common Maize Rust)",
        "scientific_name": "Puccinia sorghi",
        "status": "Diseased",
        "severity": "Moderate",
        "remedies": {
            "organic": [
                "Prioritize rust-resistant corn hybrids in future plantings and stagger planting dates to avoid peak spore arrival.",
                "Avoid excessive nitrogen fertilization, which promotes dense, humid canopies favorable to rust pustules.",
            ],
            "sanitation": [
                "Scout lower and mid-canopy leaves regularly during cool, humid weather to catch early pustule development.",
                "Till or compost heavily infected crop residue after harvest where compatible with soil conservation practices.",
            ],
            "chemical": [
                "For susceptible sweet corn or high-value seed fields exceeding economic thresholds, apply an extension-recommended strobilurin (QoI) or triazole (DMI) fungicide.",
                "Avoid unnecessary late-season sprays once the crop approaches physiological maturity.",
            ],
        },
        "medicines": [
            {
                "name": "Azoxystrobin 23% SC",
                "active_ingredient": "Azoxystrobin",
                "category": "Systemic Fungicide (QoI)",
                "usage_note": "Apply when rust pustules appear on upper leaves before tasseling per label.",
                "search_query": "Azoxystrobin 23 SC fungicide",
                "translations": {
                    "gu": {
                        "category": "સિસ્ટમિક ફૂગનાશક",
                        "usage_note": "ઉપરના પાંદડા પર રસ્ટના ફોલ્લા દેખાય ત્યારે લેબલ મુજબ છંટકાવ કરો.",
                    },
                    "hi": {
                        "category": "सिस्टमिक फफूंदनाशक",
                        "usage_note": "ऊपरी पत्तियों पर रस्ट के दाने दिखने पर लेबल निर्देशानुसार छिड़काव करें।",
                    },
                },
            },
            {
                "name": "Propiconazole 25% EC",
                "active_ingredient": "Propiconazole",
                "category": "Triazole Fungicide",
                "usage_note": "Use on susceptible hybrids at early infection stages; rotate FRAC groups.",
                "search_query": "Propiconazole 25 EC fungicide",
                "translations": {
                    "gu": {
                        "category": "ટ્રાયઝોલ ફૂગનાશક",
                        "usage_note": "શરૂઆતના ચેપ સમયે ઉપયોગ કરો અને દવાના જૂથ બદલતા રહો.",
                    },
                    "hi": {
                        "category": "ट्रायज़ोल फफूंदनाशक",
                        "usage_note": "संक्रमण की शुरुआती अवस्था में उपयोग करें और फफूंदनाशक बदलते रहें।",
                    },
                },
            },
            {
                "name": "Mancozeb 75% WP",
                "active_ingredient": "Mancozeb",
                "category": "Protectant Fungicide",
                "usage_note": "Broad-spectrum protectant spray for early rust management.",
                "search_query": "Mancozeb 75 WP fungicide",
                "translations": {
                    "gu": {
                        "category": "રક્ષણાત્મક ફૂગનાશક",
                        "usage_note": "શરૂઆતના રસ્ટ નિયંત્રણ માટે રક્ષણાત્મક છંટકાવ.",
                    },
                    "hi": {
                        "category": "सुरक्षात्मक फफूंदनाशक",
                        "usage_note": "शुरुआती रस्ट नियंत्रण के लिए सुरक्षात्मक छिड़काव।",
                    },
                },
            },
        ],
        "translations": {
            "gu": {
                "plant": "મકાઈ (Corn)",
                "disease": "મકાઈનો રસ્ટ રોગ (Corn Rust)",
                "description": "પાંદડાની સપાટી પર લાલ-ભૂરા રંગના ઉપસેલા નાના ફોલ્લા જેવા ડાઘ ફેલાય છે.",
                "visual_symptoms": [
                    "પાંદડાની બંને બાજુએ લાલ-ભૂરા રંગના ગાઢ રસ્ટ ફોલ્લા.",
                    "ગંભીર ચેપમાં પાંદડા પીળા પડીને સુકાઈ જાય છે.",
                ],
                "recommendations": [
                    "[સફાઈ] ઠંડા અને ભેજવાળા વાતાવરણમાં પાકની નિયમિત તપાસ કરો અને કાપણી પછી અવશેષો દૂર કરો.",
                    "[જૈવિક] રોગ પ્રતિકારક મકાઈની જાતો પસંદ કરો અને વધુ પડતું નાઇટ્રોજન ખાતર ટાળો.",
                    "[રાસાયણિક] જરૂર જણાય તો કૃષિ ભલામણ મુજબ એઝોક્સિસ્ટ્રોબિન અથવા પ્રોપિકોનાઝોલનો છંટકાવ કરો.",
                ],
            },
            "hi": {
                "plant": "मक्का (Corn)",
                "disease": "मक्का का रस्ट रोग (Corn Rust)",
                "description": "पत्तियों की सतह पर लाल-भूरे रंग के उभरे हुए छोटे-छोटे दाने जैसे धब्बे बन जाते हैं।",
                "visual_symptoms": [
                    "पत्तियों के दोनों तरफ घने लाल-भूरे रस्ट के फफोले।",
                    "गंभीर संक्रमण में पत्तियां पीली पड़कर सूखने लगती हैं।",
                ],
                "recommendations": [
                    "[स्वच्छता] ठंडे और नम मौसम में नियमित जांच करें और कटाई के बाद फसल अवशेष नष्ट करें।",
                    "[जैविक] रोग-प्रतिरोधी मक्का किस्में उगाएं और अत्यधिक नाइट्रोजन उर्वरक से बचें।",
                    "[रासायनिक] आवश्यकता होने पर कृषि सलाह से एज़ोक्सीस्ट्रोबिन या प्रोपिकोनाज़ोल का छिड़काव करें।",
                ],
            },
        },
    },
    "Healthy": {
        "plant": "Plant Leaf (Healthy)",
        "disease": "Healthy — No Disease Detected",
        "scientific_name": "No pathogen detected",
        "status": "Healthy",
        "severity": "Low",
        "remedies": {
            "organic": [
                "Maintain consistent root-zone watering and balanced organic nutrition to sustain natural disease resistance.",
                "Encourage beneficial insects and soil biodiversity with compost mulch.",
            ],
            "sanitation": [
                "Keep garden tools clean and inspect foliage periodically for early spots, curling, or pests.",
                "Avoid overhead evening irrigation to keep leaf surfaces dry overnight.",
            ],
            "chemical": [
                "No fungicide or pesticide treatment is needed for healthy foliage.",
                "Avoid preventive broad-spectrum sprays unless local disease pressure warrants protection.",
            ],
        },
        "medicines": [],
        "translations": {
            "gu": {
                "plant": "તંદુરસ્ત છોડનું પાંદડું",
                "disease": "તંદુરસ્ત — કોઈ રોગ જણાયો નથી",
                "description": "પાંદડા પર કોઈ રોગ કે જીવાતના લક્ષણો દેખાતા નથી; પાંદડું તંદુરસ્ત જણાય છે.",
                "visual_symptoms": [
                    "પાંદડા પર કોઈ ડાઘ, સડો કે કરચલી દેખાતી નથી.",
                ],
                "recommendations": [
                    "[સફાઈ] ખેતીના ઓજારો સ્વચ્છ રાખો અને સાંજે પાંદડા પર પાણી છાંટવાનું ટાળો.",
                    "[જૈવિક] મૂળ પાસે નિયમિત પાણી અને સંતુલિત જૈવિક ખાતર આપો.",
                    "[દવા] તંદુરસ્ત પાંદડા માટે કોઈ દવા કે ફૂગનાશકની જરૂર નથી.",
                ],
            },
            "hi": {
                "plant": "स्वस्थ पौधे की पत्ती",
                "disease": "स्वस्थ — कोई रोग नहीं पाया गया",
                "description": "पत्तियों पर किसी रोग या कीट के लक्षण नहीं हैं; पौधा स्वस्थ दिखाई देता है।",
                "visual_symptoms": [
                    "पत्तियों पर कोई धब्बा, सड़न या मुरझाना नहीं दिख रहा है।",
                ],
                "recommendations": [
                    "[स्वच्छता] बागवानी औजार साफ रखें और शाम के समय पत्तियों पर ऊपर से पानी न डालें।",
                    "[जैविक] जड़ क्षेत्र में नियमित सिंचाई और संतुलित जैविक खाद दें।",
                    "[दवा] स्वस्थ पौधे के लिए किसी भी दवा या फफूंदनाशक की आवश्यकता नहीं है।",
                ],
            },
        },
    },
    "Leaf Blight Of Grape": {
        "plant": "Grape",
        "disease": "Leaf Blight of Grape (Isariopsis Leaf Spot)",
        "scientific_name": "Pseudocercospora vitis",
        "status": "Diseased",
        "severity": "Moderate",
        "remedies": {
            "organic": [
                "Apply copper hydroxide or Bordeaux-style organic copper sprays preventively during humid weather, following label pre-harvest intervals.",
                "Train and prune vines to maximize sunlight penetration and airflow through the canopy.",
            ],
            "sanitation": [
                "Prune out heavily blighted leaves and collect fallen leaf litter after leaf drop to reduce overwintering fungi.",
                "Keep weeds controlled beneath vines to reduce lower-canopy humidity.",
            ],
            "chemical": [
                "Apply registered protectant or systemic grape fungicides (e.g., mancozeb or triazole-based programs) per local viticulture guidelines when wet conditions persist.",
                "Alternate modes of action across consecutive sprays.",
            ],
        },
        "medicines": [
            {
                "name": "Copper Hydroxide 77% WP",
                "active_ingredient": "Copper Hydroxide",
                "category": "Organic / Protectant Fungicide",
                "usage_note": "Apply preventively before rains; respect pre-harvest intervals.",
                "search_query": "Copper Hydroxide 77 WP fungicide",
                "translations": {
                    "gu": {
                        "category": "જૈવિક / રક્ષણાત્મક ફૂગનાશક",
                        "usage_note": "વરસાદ પહેલા રક્ષણાત્મક છંટકાવ કરો અને લણણી પહેલાનો સમયગાળો જાળવો.",
                    },
                    "hi": {
                        "category": "जैविक / सुरक्षात्मक फफूंदनाशक",
                        "usage_note": "बारिश से पहले छिड़काव करें और कटाई-पूर्व अंतराल का पालन करें।",
                    },
                },
            },
            {
                "name": "Mancozeb 75% WP",
                "active_ingredient": "Mancozeb",
                "category": "Protectant Fungicide",
                "usage_note": "Controls foliar blight spread during humid vineyard conditions.",
                "search_query": "Mancozeb 75 WP fungicide for grapes",
                "translations": {
                    "gu": {
                        "category": "રક્ષણાત્મક ફૂગનાશક",
                        "usage_note": "ભેજવાળા વાતાવરણમાં પાંદડાનો સુકારો ફેલાતો અટકાવે છે.",
                    },
                    "hi": {
                        "category": "सुरक्षात्मक फफूंदनाशक",
                        "usage_note": "नमी वाले मौसम में पत्ती झुलसा के फैलाव को रोकता है।",
                    },
                },
            },
        ],
        "translations": {
            "gu": {
                "plant": "દ્રાક્ષ (Grape)",
                "disease": "દ્રાક્ષનો લીફ બ્લાઈટ રોગ (Leaf Blight)",
                "description": "પાંદડા પર સ્પષ્ટ કિનારીવાળા ઘેરા ભૂરા-લાલ ડાઘ દેખાય છે જે ધીમે ધીમે પાંદડાના આધાર તરફ ફેલાય છે.",
                "visual_symptoms": [
                    "પાંદડાની કિનારી પર પીળાશ અને ભૂરા-લાલ સુકારાના ડાઘ.",
                    "ચેપગ્રસ્ત પાંદડાની પાછળના ભાગે નાના કાળા ટપકાં.",
                ],
                "recommendations": [
                    "[સફાઈ] અસરગ્રસ્ત પાંદડા કાપી નાખો અને નીચે પડેલા પાંદડા ભેગા કરી દૂર કરો.",
                    "[જૈવિક] વેલાની છાંટણી કરી હવા-ઉજાસ વધારો અને કોપર હાઇડ્રોક્સાઇડનો છંટકાવ કરો.",
                    "[રાસાયણિક] સતત ભેજવાળા વાતાવરણમાં કૃષિ ભલામણ મુજબ મેન્કોઝેબનો ઉપયોગ કરો.",
                ],
            },
            "hi": {
                "plant": "अंगूर (Grape)",
                "disease": "अंगूर का लीफ ब्लाइट रोग (Leaf Blight)",
                "description": "पत्तियों पर स्पष्ट किनारों वाले गहरे भूरे धब्बे दिखाई देते हैं जो धीरे-धीरे पूरी पत्ती में फैल जाते हैं।",
                "visual_symptoms": [
                    "पत्ती के किनारों पर पीलापन और लाल-भूरे झुलसा धब्बे।",
                    "संक्रमित पत्तियों के निचले हिस्से में छोटे काले धब्बे।",
                ],
                "recommendations": [
                    "[स्वच्छता] संक्रमित पत्तियों को हटा दें और गिरे हुए पत्तों को साफ करें।",
                    "[जैविक] छंटाई करके हवा और धूप बढ़ाएं तथा कॉपर हाइड्रॉक्साइड का छिड़काव करें।",
                    "[रासायनिक] लगातार नमी रहने पर कृषि सलाह से मैन्कोज़ेब का प्रयोग करें।",
                ],
            },
        },
    },
    "Lycorma Delicatula": {
        "plant": "Multiple Woody Hosts (Grape, Fruit & Ornamental Trees)",
        "disease": "Spotted Lanternfly Infestation",
        "scientific_name": "Lycorma delicatula",
        "status": "Pest Detected",
        "severity": "High",
        "remedies": {
            "organic": [
                "Scrape and destroy overwintering egg masses (coated in gray mud-like secretion) into rubbing alcohol or hand sanitizer during fall and winter.",
                "Use wildlife-safe sticky/circle trunk traps and insecticidal soap or neem oil sprays on early instar nymphs.",
            ],
            "sanitation": [
                "Check vehicles, firewood, outdoor furniture, and nursery stock before moving them out of quarantined areas.",
                "Remove preferred invasive host trees such as Tree of Heaven (Ailanthus altissima) where permitted, and clean honeydew/sooty mold residue.",
            ],
            "chemical": [
                "Report sightings to state or local agriculture authorities if Spotted Lanternfly is newly detected in your region.",
                "For severe vineyard or orchard infestations, consult extension specialists for targeted contact or systemic insecticide options (avoiding applications during bloom to protect pollinators).",
            ],
        },
        "medicines": [
            {
                "name": "Insecticidal Soap / Potassium Salts of Fatty Acids",
                "active_ingredient": "Potassium Salts of Fatty Acids",
                "category": "Organic Contact Control",
                "usage_note": "Effective on early nymph stages when sprayed directly; safer for beneficials once dry.",
                "search_query": "Insecticidal soap spray for garden pests",
                "translations": {
                    "gu": {
                        "category": "જૈવિક સંપર્ક નિયંત્રણ",
                        "usage_note": "નાની અવસ્થાની જીવાત પર સીધો છંટકાવ અસરકારક છે.",
                    },
                    "hi": {
                        "category": "जैविक संपर्क नियंत्रण",
                        "usage_note": "शुरुआती निम्फ अवस्था पर सीधा छिड़काव प्रभावी होता है।",
                    },
                },
            },
            {
                "name": "Neem Oil Spray (Cold-Pressed / Azadirachtin)",
                "active_ingredient": "Azadirachtin",
                "category": "Botanical Insecticide",
                "usage_note": "Helps deter nymphs and young pests; apply during evening hours.",
                "search_query": "Neem oil insecticide spray for plants",
                "translations": {
                    "gu": {
                        "category": "વાનસ્પતિક જંતુનાશક",
                        "usage_note": "જીવાતને દૂર રાખવા સાંજના સમયે છંટકાવ કરો.",
                    },
                    "hi": {
                        "category": "वानस्पतिक कीटनाशक",
                        "usage_note": "कीट नियंत्रण हेतु शाम के समय छिड़काव करें।",
                    },
                },
            },
        ],
        "translations": {
            "gu": {
                "plant": "દ્રાક્ષ અને ફળઝાડ (Woody Hosts)",
                "disease": "સ્પોટેડ લેન્ટર્નફ્લાય જીવાત (Lycorma delicatula)",
                "description": "ભૂરા આગળના પાંખો પર કાળા ટપકાં અને પાછળના પાંખોમાં લાલ રંગ ધરાવતી નુકસાનકારક જીવાત.",
                "visual_symptoms": [
                    "કાળા ટપકાંવાળા ભૂરા પાંખો અને લાલ પાછલા પાંખોવાળું કીટક.",
                    "થડ પર ભૂખરા માટી જેવા ઈંડાના સમૂહ અને મધ જેવો ચીકણો પદાર્થ.",
                ],
                "recommendations": [
                    "[સફાઈ] થડ પરથી ઈંડાના સમૂહ ખોતરીને નાશ કરો અને વાહનો કે લાકડાની તપાસ કરો.",
                    "[જૈવિક] જીવાતના નાના બચ્ચા પર ઇન્સેક્ટિસાઇડલ સોપ અથવા નીમ ઓઇલનો છંટકાવ કરો.",
                    "[રાસાયણિક] સ્થાનિક કૃષિ વિભાગને જાણ કરો અને ભારે ઉપદ્રવમાં નિષ્ણાતની સલાહ લો.",
                ],
            },
            "hi": {
                "plant": "अंगूर एवं फलदार वृक्ष (Woody Hosts)",
                "disease": "स्पॉटेड लैंटर्नफ्लाई कीट (Lycorma delicatula)",
                "description": "काले धब्बों वाले भूरे अगले पंख और लाल पिछले पंख वाला रस चूसने वाला कीट।",
                "visual_symptoms": [
                    "काले धब्बों वाले भूरे पंख और लाल निचले पंख वाला कीट।",
                    "तने पर मिट्टी जैसे अंडों के गुच्छे और चिपचिपा स्राव।",
                ],
                "recommendations": [
                    "[स्वच्छता] तने से अंडों के गुच्छे खुरचकर नष्ट करें और वाहनों/लकड़ी की जांच करें।",
                    "[जैविक] कीट के निम्फ पर कीटनाशक साबुन या नीम तेल का छिड़काव करें।",
                    "[रासायनिक] स्थानीय कृषि अधिकारियों को सूचित करें और भारी प्रकोप में विशेषज्ञ सलाह लें।",
                ],
            },
        },
    },
    "Tomato Spot Blight": {
        "plant": "Tomato",
        "disease": "Tomato Spot Blight (Septoria / Fish-Eye Leaf Spot)",
        "scientific_name": "Septoria lycopersici",
        "status": "Diseased",
        "severity": "Moderate",
        "remedies": {
            "organic": [
                "Apply organic copper-based or Bacillus subtilis bio-fungicide sprays at the first sign of lower-leaf spots.",
                "Mulch beneath tomato plants with clean straw or plastic mulch to block soil splash onto lower foliage.",
            ],
            "sanitation": [
                "Remove and discard infected lower leaves promptly (do not compost diseased foliage) and sanitize pruning shears between plants.",
                "Water only at the base via drip irrigation and practice a 2–3 year rotation away from solanaceous crops.",
            ],
            "chemical": [
                "Use a labeled protectant fungicide such as chlorothalonil or mancozeb on a 7–10 day schedule during wet weather, observing pre-harvest intervals.",
                "Ensure thorough coverage of lower leaf undersides.",
            ],
        },
        "medicines": [
            {
                "name": "Copper Oxychloride 50% WP",
                "active_ingredient": "Copper Oxychloride",
                "category": "Organic / Protectant Fungicide",
                "usage_note": "Spray lower and middle foliage thoroughly at first spot appearance.",
                "search_query": "Copper Oxychloride 50 WP fungicide tomato",
                "translations": {
                    "gu": {
                        "category": "જૈવિક / રક્ષણાત્મક ફૂગનાશક",
                        "usage_note": "નીચેના પાંદડા પર પ્રથમ ડાઘ દેખાય ત્યારે બંને બાજુ છંટકાવ કરો.",
                    },
                    "hi": {
                        "category": "जैविक / सुरक्षात्मक फफूंदनाशक",
                        "usage_note": "निचली पत्तियों पर पहला धब्बा दिखते ही अच्छी तरह छिड़काव करें।",
                    },
                },
            },
            {
                "name": "Chlorothalonil 75% WP",
                "active_ingredient": "Chlorothalonil",
                "category": "Protectant Fungicide",
                "usage_note": "7–10 day protective spray in wet weather; observe harvest interval.",
                "search_query": "Chlorothalonil 75 WP fungicide",
                "translations": {
                    "gu": {
                        "category": "રક્ષણાત્મક ફૂગનાશક",
                        "usage_note": "ભેજવાળા વાતાવરણમાં 7–10 દિવસે છંટકાવ કરો અને લણણી અવધિનું પાલન કરો.",
                    },
                    "hi": {
                        "category": "सुरक्षात्मक फफूंदनाशक",
                        "usage_note": "नमी वाले मौसम में 7–10 दिन के अंतराल पर उपयोग करें।",
                    },
                },
            },
            {
                "name": "Bacillus subtilis Bio-Fungicide",
                "active_ingredient": "Bacillus subtilis",
                "category": "Bio-Fungicide",
                "usage_note": "Preventive biological foliar spray to slow spore germination.",
                "search_query": "Bacillus subtilis bio fungicide liquid",
                "translations": {
                    "gu": {
                        "category": "જૈવિક ફૂગનાશક",
                        "usage_note": "ફૂગના બીજાણુંનો ફેલાવો રોકવા માટે જૈવિક છંટકાવ.",
                    },
                    "hi": {
                        "category": "जैव-फफूंदनाशक",
                        "usage_note": "फफूंद के प्रसार को रोकने के लिए जैविक छिड़काव।",
                    },
                },
            },
        ],
        "translations": {
            "gu": {
                "plant": "ટામેટા (Tomato)",
                "disease": "ટામેટાનો સ્પોટ બ્લાઈટ (Septoria Leaf Spot)",
                "description": "નીચેના પાંદડા પર ઘેરી ભૂરી કિનારી અને રાખોડી-સફેદ મધ્યભાગવાળા નાના ગોળ ડાઘ (માછલીની આંખ જેવા) દેખાય છે.",
                "visual_symptoms": [
                    "પાંદડા પર ઘેરા ભૂરા કિનારા અને સફેદ-રાખોડી કેન્દ્રવાળા ગોળ ડાઘ.",
                    "ડાઘના મધ્યમાં નાના કાળા દાણા; ગંભીર સ્થિતિમાં પાંદડા પીળા પડી ખરી પડે છે.",
                ],
                "recommendations": [
                    "[સફાઈ] ચેપગ્રસ્ત નીચેના પાંદડા તરત દૂર કરો અને મૂળ પાસે ટપક પદ્ધતિથી પાણી આપો.",
                    "[જૈવિક] જમીનની છાંટ રોકવા મલ્ચિંગ કરો અને કોપર અથવા બેસિલસ સબટિલિસ છાંટો.",
                    "[રાસાયણિક] ભેજવાળા વાતાવરણમાં લેબલ મુજબ ક્લોરોથેલોનિલ અથવા મેન્કોઝેબનો છંટકાવ કરો.",
                ],
            },
            "hi": {
                "plant": "टमाटर (Tomato)",
                "disease": "टमाटर का स्पॉट ब्लाइट (Septoria Leaf Spot)",
                "description": "निचली पत्तियों पर गहरे भूरे किनारों और धूसर-सफेद केंद्र वाले छोटे गोल धब्बे दिखाई देते हैं।",
                "visual_symptoms": [
                    "पत्तियों पर गहरे भूरे किनारों और धूसर केंद्र वाले गोल धब्बे।",
                    "धब्बों के भीतर छोटे काले दाने; अधिक प्रकोप में पत्तियां पीली होकर गिर जाती हैं।",
                ],
                "recommendations": [
                    "[स्वच्छता] संक्रमित निचली पत्तियां तुरंत हटाएं और केवल जड़ के पास सिंचाई करें।",
                    "[जैविक] मिट्टी के छींटे रोकने के लिए मल्चिंग करें और कॉपर या बैसिलस सबटिलिस स्प्रे करें।",
                    "[रासायनिक] नमी वाले मौसम में लेबल निर्देशानुसार क्लोरोथैलोनिल या मैन्कोज़ेब का उपयोग करें।",
                ],
            },
        },
    },
    "Tomato Target Spot": {
        "plant": "Tomato",
        "disease": "Tomato Target Spot",
        "scientific_name": "Corynespora cassiicola",
        "status": "Diseased",
        "severity": "Moderate",
        "remedies": {
            "organic": [
                "Apply copper or biological protectant sprays (e.g., Bacillus amyloliquefaciens) early when warm, humid conditions favor spread.",
                "Increase plant spacing and stake/prune lower suckers to improve inner-canopy ventilation.",
            ],
            "sanitation": [
                "Remove heavily spotted lower leaves from the inner crown and clear all plant debris at the end of the season.",
                "Avoid working in wet tomato foliage to prevent mechanical spore transfer, and rotate crops away from tomatoes/peppers.",
            ],
            "chemical": [
                "Apply extension-recommended fungicides targeting Corynespora (such as azoxystrobin, difenoconazole, or chlorothalonil rotations) in high-humidity periods.",
                "Follow label rotation limits to avoid fungicide resistance.",
            ],
        },
        "medicines": [
            {
                "name": "Azoxystrobin 23% SC",
                "active_ingredient": "Azoxystrobin",
                "category": "Systemic Fungicide",
                "usage_note": "Effective when applied early under warm, humid conditions; rotate FRAC groups.",
                "search_query": "Azoxystrobin 23 SC fungicide tomato",
                "translations": {
                    "gu": {
                        "category": "સિસ્ટમિક ફૂગનાશક",
                        "usage_note": "ગરમ અને ભેજવાળા વાતાવરણમાં શરૂઆતમાં છંટકાવ અસરકારક છે.",
                    },
                    "hi": {
                        "category": "सिस्टमिक फफूंदनाशक",
                        "usage_note": "गर्म और नम मौसम में शुरुआती छिड़काव प्रभावी है; रसायनों का चक्र बदलें।",
                    },
                },
            },
            {
                "name": "Copper Hydroxide 77% WP",
                "active_ingredient": "Copper Hydroxide",
                "category": "Organic Protectant",
                "usage_note": "Helps slow foliar lesion spread when combined with lower-leaf pruning.",
                "search_query": "Copper Hydroxide 77 WP fungicide",
                "translations": {
                    "gu": {
                        "category": "જૈવિક રક્ષણાત્મક",
                        "usage_note": "નીચેના પાંદડાની છાંટણી સાથે ચેપ ફેલાતો ધીમો પાડે છે.",
                    },
                    "hi": {
                        "category": "जैविक सुरक्षात्मक",
                        "usage_note": "निचली पत्तियों की छंटाई के साथ रोग के फैलाव को धीमा करता है।",
                    },
                },
            },
            {
                "name": "Difenoconazole 25% EC",
                "active_ingredient": "Difenoconazole",
                "category": "Triazole Fungicide",
                "usage_note": "Use under agricultural guidance in severe target spot outbreaks.",
                "search_query": "Difenoconazole 25 EC fungicide",
                "translations": {
                    "gu": {
                        "category": "ટ્રાયઝોલ ફૂગનાશક",
                        "usage_note": "તીવ્ર ઉપદ્રવમાં કૃષિ નિષ્ણાતની સલાહ મુજબ ઉપયોગ કરો.",
                    },
                    "hi": {
                        "category": "ट्रायज़ोल फफूंदनाशक",
                        "usage_note": "गंभीर प्रकोप में कृषि विशेषज्ञ की सलाह से उपयोग करें।",
                    },
                },
            },
        ],
        "translations": {
            "gu": {
                "plant": "ટામેટા (Tomato)",
                "disease": "ટામેટાનો ટાર્ગેટ સ્પોટ રોગ (Target Spot)",
                "description": "પાંદડા પર આછા ભૂરા મધ્યભાગ અને ઘેરા કિનારાવાળા ગોળાકાર ડાઘ દેખાય છે જે અંદરની ડાળીઓથી શરૂ થાય છે.",
                "visual_symptoms": [
                    "આછા ભૂરા કેન્દ્ર અને ઘેરી કિનારીવાળા ગોળ ડાઘ.",
                    "રોગની શરૂઆત સામાન્ય રીતે છોડના અંદરના નીચેના ભાગથી થાય છે અને ફળ પર પણ ખાડા જેવા ડાઘ પડી શકે છે.",
                ],
                "recommendations": [
                    "[સફાઈ] અંદરના વધુ ડાઘવાળા નીચેના પાંદડા દૂર કરો અને ભીના પાકમાં કામ કરવાનું ટાળો.",
                    "[જૈવિક] છોડ વચ્ચે યોગ્ય અંતર રાખો અને કોપર અથવા જૈવિક ફૂગનાશકનો છંટકાવ કરો.",
                    "[રાસાયણિક] ભેજવાળા વાતાવરણમાં કૃષિ ભલામણ મુજબ એઝોક્સિસ્ટ્રોબિન અથવા ડાયફેનોકોનાઝોલ વાપરો.",
                ],
            },
            "hi": {
                "plant": "टमाटर (Tomato)",
                "disease": "टमाटर का टारगेट स्पॉट रोग (Target Spot)",
                "description": "पत्तियों पर हल्के भूरे केंद्र और गहरे किनारों वाले लगभग गोल धब्बे बनते हैं जो अंदर की पत्तियों से शुरू होते हैं।",
                "visual_symptoms": [
                    "हल्के भूरे केंद्र और गहरे किनारों वाले गोल धब्बे।",
                    "लक्षण आमतौर पर निचले अंदरूनी हिस्से से शुरू होते हैं और फलों पर भी धंसे हुए धब्बे बन सकते हैं।",
                ],
                "recommendations": [
                    "[स्वच्छता] निचली संक्रमित पत्तियां हटाएं और गीली फसल में काम करने से बचें।",
                    "[जैविक] पौधों के बीच हवा का संचार बढ़ाएं और कॉपर या जैविक स्प्रे करें।",
                    "[रासायनिक] अधिक नमी में कृषि सलाह से एज़ोक्सीस्ट्रोबिन या डाइफेनोकोनाज़ोल का उपयोग करें।",
                ],
            },
        },
    },
}

FALLBACK_ADVISORIES: Dict[str, Dict[str, Any]] = {
    "low_confidence": {
        "plant": "Unconfirmed Plant Species",
        "disease": "Inconclusive Screening Result (Low Confidence < 70%)",
        "scientific_name": "N/A — Confidence below 70% threshold",
        "status": "Uncertain",
        "severity": "Moderate",
        "description": (
            "The model's prediction confidence is below 70%. The image may contain "
            "poor lighting, motion blur, complex background clutter, multiple overlapping "
            "symptoms, or a plant condition outside the currently trained classes."
        ),
        "visual_symptoms": [
            "Automated screening could not reliably match visual patterns to a known class.",
            "Capture a sharp, well-lit close-up of a single affected leaf against a plain background.",
        ],
        "remedies": {
            "organic": [
                "Retake the photograph in natural daylight with the affected leaf filling most of the frame.",
                "Avoid drastic chemical treatments until the condition is confirmed.",
            ],
            "sanitation": [
                "Isolate or monitor the plant and inspect nearby leaves for clearer diagnostic symptoms.",
                "Sanitize pruning tools after handling symptomatic foliage as a precaution.",
            ],
            "chemical": [
                "Do not apply targeted pesticides or fungicides based solely on an inconclusive (< 70%) prediction.",
                "Consult a local agricultural extension office or certified agronomist for confirmation.",
            ],
        },
        "recommendations": [
            "Retake a clear, well-lit close-up photo of a single leaf against a neutral background.",
            "Compare symptoms on multiple leaves of the same plant rather than relying on one photo.",
            "Avoid applying targeted chemical sprays until a higher-confidence match or expert review is obtained.",
            "Consult a local agricultural extension specialist if symptoms worsen or spread.",
        ],
        "medicines": [],
        "translations": {
            "gu": {
                "plant": "અનિશ્ચિત છોડની પ્રજાતિ",
                "disease": "અસ્પષ્ટ પરિણામ (ઓછો વિશ્વાસ < 70%)",
                "description": "મોડેલનો વિશ્વાસ 70% થી ઓછો છે. ફોટો ઝાંખો, ઓછા પ્રકાશવાળો અથવા અજાણ્યા રોગનો હોઈ શકે છે.",
                "visual_symptoms": [
                    "સ્પષ્ટ અને પૂરતા પ્રકાશમાં એક જ પાંદડાનો નજીકનો ફોટો ફરી લો.",
                ],
                "recommendations": [
                    "દિવસના કુદરતી પ્રકાશમાં પાંદડાનો સ્પષ્ટ ફોટો અપલોડ કરો.",
                    "અનિશ્ચિત પરિણામ પરથી કોઈપણ રાસાયણિક દવા ખરીદશો કે છાંટશો નહીં.",
                    "વધુ ચોક્કસ તપાસ માટે સ્થાનિક કૃષિ નિષ્ણાતનો સંપર્ક કરો.",
                ],
            },
            "hi": {
                "plant": "अपुष्ट पौधे की प्रजाति",
                "disease": "अनिर्णायक परिणाम (कम विश्वास < 70%)",
                "description": "मॉडल का विश्वास स्कोर 70% से कम है। फोटो धुंधली, कम रोशनी वाली या किसी अन्य पौधे की हो सकती है।",
                "visual_symptoms": [
                    "साफ रोशनी और सादी पृष्ठभूमि में एक पत्ती की नज़दीकी फोटो दोबारा लें।",
                ],
                "recommendations": [
                    "प्राकृतिक रोशनी में एक साफ पत्ती की स्पष्ट फोटो दोबारा अपलोड करें।",
                    "कम विश्वास (< 70%) वाले परिणाम पर कोई रासायनिक दवा न खरीदें और न छिड़कें।",
                    "सही पुष्टि के लिए स्थानीय कृषि विशेषज्ञ से सलाह लें।",
                ],
            },
        },
    },
    "unknown": {
        "plant": "Unsupported or Unrecognized Subject",
        "disease": "Unsupported Class / Non-Leaf Input",
        "scientific_name": "N/A",
        "status": "Uncertain",
        "severity": "Low",
        "description": (
            "This input could not be matched to any supported plant disease class in the "
            "knowledge base. AI screening is limited to the supported crop conditions."
        ),
        "visual_symptoms": [
            "No matching visual profile found in the current disease advisory database.",
        ],
        "remedies": {
            "organic": ["Upload a close-up photo of a plant leaf from a supported crop."],
            "sanitation": ["Monitor plant health and keep tools clean when inspecting symptomatic crops."],
            "chemical": ["Seek local agronomic advice before applying any chemical treatment."],
        },
        "recommendations": [
            "Verify that the uploaded photo clearly shows a plant leaf from a supported crop.",
            "Ensure the leaf is in focus, well-lit, and free of heavy glare or shadows.",
            "Consult an agricultural expert for plants or pests not covered by the model.",
        ],
        "medicines": [],
        "translations": {
            "gu": {
                "plant": "અસમર્થિત છોડ અથવા અસ્પષ્ટ વિષય",
                "disease": "અસમર્થિત વર્ગ / પાંદડું ઓળખાયું નથી",
                "description": "આ ફોટો વર્તમાન માન્ય પાક અથવા રોગની યાદીમાં મેળ ખાતો નથી.",
                "visual_symptoms": ["વર્તમાન ડેટાબેઝમાં મેળ ખાતા લક્ષણો મળ્યા નથી."],
                "recommendations": [
                    "સમર્થિત પાકના પાંદડાનો સ્પષ્ટ નજીકનો ફોટો અપલોડ કરો.",
                    "અન્ય પાકો માટે સ્થાનિક કૃષિ નિષ્ણાતની સલાહ લો.",
                ],
            },
            "hi": {
                "plant": "असमर्थित पौधा या अज्ञात विषय",
                "disease": "असमर्थित वर्ग / पत्ती पहचानी नहीं गई",
                "description": "यह छवि वर्तमान समर्थित फसल या रोग श्रेणियों से मेल नहीं खाती।",
                "visual_symptoms": ["वर्तमान डेटाबेस में कोई मेल खाता लक्षण प्रोफ़ाइल नहीं मिला।"],
                "recommendations": [
                    "समर्थित फसल की पत्ती की स्पष्ट और नज़दीकी फोटो अपलोड करें।",
                    "अन्य फसलों या कीटों के लिए कृषि विशेषज्ञ से सलाह लें।",
                ],
            },
        },
    },
}


def extract_symptom_sentences(raw_texts: Sequence[str], max_bullets: int = 3) -> List[str]:
    """
    Parse paired dataset descriptions and extract concise, non-boilerplate
    visual symptom sentences.
    """
    if not raw_texts:
        return []

    boilerplate_patterns = (
        r"^based on (my )?observation",
        r"^through observation",
        r"^according to (the )?(observation|image)",
        r"^after observation",
        r"^for this image",
        r"^it is evident from the image",
        r"^i (notice|see|have noticed|confirm)",
        r"^this (anomaly|situation|symptom )?may be caused by",
        r"^these (abnormal situations|spots) (are|may be)",
    )

    seen = set()
    bullets: List[str] = []

    for text in raw_texts:
        cleaned = re.sub(r"\s+", " ", text).strip()
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        for sentence in sentences:
            s = sentence.strip()
            if len(s) < 25:
                continue
            s = re.sub(
                r"^(based on (my )?observation|through observation|according to (the )?(observation|image)|after observation|for this image|it is evident from the image(?: that)?),?\s*",
                "",
                s,
                flags=re.IGNORECASE,
            ).strip()
            s = re.sub(
                r"^(i (find that|notice|see|have noticed)(?: that)?|you can see)\s*",
                "",
                s,
                flags=re.IGNORECASE,
            ).strip()
            if not s:
                continue
            s = s[0].upper() + s[1:]
            lower = s.lower()
            if any(re.match(pat, lower) for pat in boilerplate_patterns):
                continue
            if lower in seen:
                continue
            seen.add(lower)
            bullets.append(s)
            if len(bullets) >= max_bullets:
                return bullets

    return bullets


def build_recommendations_list(remedies: Dict[str, List[str]]) -> List[str]:
    """Flatten categorized remedies into a concise ordered recommendations list."""
    ordered: List[str] = []
    for category, label in (
        ("sanitation", "Sanitation"),
        ("organic", "Organic / Cultural"),
        ("chemical", "Chemical / Extension"),
    ):
        for item in remedies.get(category, []):
            ordered.append(f"[{label}] {item}")
    return ordered


def collect_dataset_texts(
    target_classes: Sequence[str],
    max_scan: int = 3000,
    samples_per_class: int = 3,
) -> Dict[str, List[str]]:
    """Stream HF dataset and collect representative paired `text` entries."""
    targets = set(target_classes)
    collected: Dict[str, List[str]] = defaultdict(list)
    dataset = load_plant_dataset(split="train", streaming=True)

    for idx, example in enumerate(dataset):
        if idx >= max_scan:
            break
        cls_name = str(example.get("class", "")).strip()
        text_val = str(example.get("text", "")).strip()
        if cls_name in targets and text_val and len(collected[cls_name]) < samples_per_class:
            if text_val not in collected[cls_name]:
                collected[cls_name].append(text_val)
        if len(collected) == len(targets) and all(
            len(collected[c]) >= samples_per_class for c in targets
        ):
            break

    return dict(collected)


def build_disease_info(
    target_classes: Sequence[str],
    dataset_texts: Dict[str, List[str]],
    confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
) -> Dict[str, Any]:
    """Assemble structured advisory dictionary with medicines and EN/GU/HI translations."""
    classes_payload: Dict[str, Dict[str, Any]] = {}

    for cls_name in target_classes:
        meta = CURATED_CLASS_METADATA.get(cls_name)
        raw_texts = dataset_texts.get(cls_name, [])
        extracted_symptoms = extract_symptom_sentences(raw_texts, max_bullets=3)
        excerpt = raw_texts[0][:400].strip() if raw_texts else ""
        if raw_texts and len(raw_texts[0]) > 400:
            excerpt += "..."

        if meta is None:
            remedies = {
                "organic": ["Improve airflow, monitor moisture, and remove heavily affected leaves."],
                "sanitation": ["Sanitize pruning tools and isolate symptomatic plants."],
                "chemical": ["Consult local agricultural extension guidance before applying treatments."],
            }
            entry = {
                "plant": cls_name.split()[0] if cls_name else "Plant",
                "disease": cls_name,
                "scientific_name": "Pending taxonomic review",
                "status": "Healthy" if "healthy" in cls_name.lower() else "Diseased",
                "severity": "Low" if "healthy" in cls_name.lower() else "Moderate",
                "description": extracted_symptoms[0] if extracted_symptoms else f"Condition classified as {cls_name}.",
                "visual_symptoms": extracted_symptoms or [f"Visual symptoms consistent with {cls_name}."],
                "dataset_text_sample": excerpt,
                "remedies": remedies,
                "recommendations": build_recommendations_list(remedies),
                "medicines": [],
                "translations": {},
            }
        else:
            remedies = meta["remedies"]
            description = (
                " ".join(extracted_symptoms[:2])
                if extracted_symptoms
                else f"{meta['disease']} ({meta['scientific_name']})."
            )
            entry = {
                "plant": meta["plant"],
                "disease": meta["disease"],
                "scientific_name": meta["scientific_name"],
                "status": meta["status"],
                "severity": meta["severity"],
                "description": description,
                "visual_symptoms": extracted_symptoms or [f"Characteristic symptoms of {meta['disease']}."],
                "dataset_text_sample": excerpt,
                "remedies": remedies,
                "recommendations": build_recommendations_list(remedies),
                "medicines": meta.get("medicines", []),
                "translations": meta.get("translations", {}),
            }

        classes_payload[cls_name] = entry

    return {
        "schema_version": "2.0.0",
        "source_dataset": "Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified",
        "confidence_threshold": confidence_threshold,
        "supported_languages": ["en", "gu", "hi"],
        "disclaimers": LOCALIZED_DISCLAIMERS,
        "plant_translations": PLANT_TRANSLATIONS,
        "classes": classes_payload,
        "fallbacks": FALLBACK_ADVISORIES,
    }


def extract_and_save_disease_info(
    class_names_path: Path = DEFAULT_CLASS_NAMES_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    max_scan: int = 3000,
) -> Dict[str, Any]:
    """Run extraction from Hugging Face paired text and write `backend/app/disease_info.json`."""
    class_to_index, _ = load_class_mapping(class_names_path)
    target_classes = list(class_to_index.keys())

    dataset_texts = collect_dataset_texts(target_classes, max_scan=max_scan)
    payload = build_disease_info(target_classes, dataset_texts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(
        f"[OK] Exported multilingual advisory knowledge base for {len(payload['classes'])} classes "
        f"(plus {len(payload['fallbacks'])} fallback entries) to {output_path}"
    )
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract disease advisory JSON from Hugging Face dataset.")
    parser.add_argument("--class-names", type=Path, default=DEFAULT_CLASS_NAMES_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--max-scan", type=int, default=3000)
    args = parser.parse_args()

    extract_and_save_disease_info(
        class_names_path=args.class_names,
        output_path=args.output,
        max_scan=args.max_scan,
    )
