"""Minimal-pair corpus: frame 'The X is in the Y.' Nine Busa/Thomistic modes of 'in'."""
CORPUS = {
    "1_locative": [("water","vessel"),("coin","pocket"),("stone","courtyard"),("ash","furnace"),("scroll","chest"),("oil","lamp")],
    "2_integral_part": [("beam","wall"),("keystone","arch"),("gear","clockwork"),("plank","hull"),("thread","tapestry"),("step","staircase")],
    "3_taxonomic_species": [("triangle","polygon"),("sparrow","vertebrate"),("prime","integer"),("oak","flora"),("sonnet","lyric"),("dialect","language")],
    "4_constitutive_genus": [("animal","human"),("polygon","hexagon"),("substance","organism"),("number","fraction"),("vessel","chalice"),("line","triangle")],
    "5_formal_inherence": [("curvature","bronze"),("tension","string"),("heat","iron"),("pitch","resonance"),("symmetry","crystal"),("sharpness","blade")],
    "6_virtual_causal": [("theorem","axioms"),("oak","acorn"),("trajectory","impulse"),("cadence","overture"),("harvest","seed"),("corollary","premise")],
    "7_teleological": [("silence","cadence"),("equilibrium","oscillation"),("healing","decoction"),("resting","descent"),("clarity","distillation"),("shelter","architecture")],
    "8_intentional": [("labyrinth","architect"),("melody","listener"),("theorem","geometer"),("diagnosis","physician"),("constellation","navigator"),("counterpoint","composer")],
    "9_reflexive_reditio": [("contradiction","inference"),("error","judgment"),("certainty","apprehension"),("bias","estimation"),("doubt","reflection"),("premise","deduction")],
}
def sentences():
    for mode, pairs in CORPUS.items():
        for x, y in pairs:
            yield mode, x, y, f"The {x} is in the {y}."
            yield mode + "__swap", y, x, f"The {y} is in the {x}."  # for asymmetry test (Delta-v sign flip)

# ---- expansion to 30 pairs per mode ----
_EXTRA = {
    "1_locative": [("book","drawer"),("key","lock"),("fish","pond"),("wine","cellar"),("letter","envelope"),("seed","jar"),("rope","barn"),("lamp","hallway"),("bread","oven"),("nail","toolbox"),("sand","bucket"),("candle","window"),("tea","kettle"),("shoe","closet"),("map","satchel"),("fruit","basket"),("wheat","granary"),("boat","harbor"),("blanket","trunk"),("ink","bottle"),("rain","barrel"),("ring","box"),("cheese","cellar"),("sword","scabbard")],
    "2_integral_part": [("spoke","wheel"),("rafter","roof"),("page","manuscript"),("rung","ladder"),("hinge","door"),("chapter","novel"),("pillar","temple"),("string","harp"),("petal","blossom"),("rib","hull"),("verse","psalm"),("brick","chimney"),("key","keyboard"),("lens","telescope"),("sleeve","coat"),("branch","tree"),("tile","mosaic"),("valve","engine"),("column","portico"),("movement","symphony"),("bolt","bridge"),("pane","window"),("stave","barrel"),("room","house")],
    "3_taxonomic_species": [("lion","feline"),("square","rectangle"),("sapphire","gem"),("haiku","poem"),("trout","fish"),("walnut","nut"),("waltz","dance"),("sparrow","bird"),("cobalt","metal"),("sonata","composition"),("rose","shrub"),("granite","rock"),("tango","dance"),("cedar","conifer"),("ellipse","conic"),("tulip","bulb"),("oboe","woodwind"),("viper","serpent"),("quartz","mineral"),("sedan","automobile"),("elegy","lament"),("cutlass","sword"),("beetle","insect"),("rye","grain")],
    "4_constitutive_genus": [("mammal","whale"),("metal","bronze"),("shape","circle"),("color","crimson"),("tree","maple"),("instrument","violin"),("vehicle","tram"),("fruit","cherry"),("tool","hammer"),("gem","ruby"),("bird","falcon"),("grain","barley"),("dance","minuet"),("fish","salmon"),("flower","lily"),("poem","sonnet"),("liquid","wine"),("music","fugue"),("weapon","spear"),("building","cathedral"),("cloth","velvet"),("insect","wasp"),("figure","pentagon"),("food","bread")],
    "5_formal_inherence": [("warmth","hearth"),("brittleness","glass"),("weight","anvil"),("brightness","flame"),("color","petal"),("hardness","diamond"),("fragrance","jasmine"),("roundness","pearl"),("coldness","ice"),("softness","wool"),("sweetness","honey"),("luster","silver"),("bitterness","wormwood"),("smoothness","marble"),("loudness","thunder"),("elasticity","rubber"),("stillness","lake"),("fluidity","mercury"),("density","lead"),("sourness","lemon"),("transparency","crystal"),("rigidity","steel"),("sheen","satin"),("roughness","bark")],
    "6_virtual_causal": [("river","spring"),("fire","spark"),("conclusion","argument"),("tree","kernel"),("echo","shout"),("bloom","bulb"),("answer","question"),("flood","rainfall"),("novel","outline"),("harvest","sowing"),("verdict","evidence"),("symphony","motif"),("bread","dough"),("wisdom","study"),("avalanche","snowpack"),("law","principle"),("statue","marble"),("recovery","remedy"),("future","present"),("flame","kindling"),("storm","pressure"),("result","premises"),("cathedral","blueprint"),("sum","addends")],
    "7_teleological": [("repose","journey"),("wholeness","mending"),("rest","labor"),("knowledge","inquiry"),("peace","negotiation"),("harvest","tilling"),("understanding","study"),("virtue","discipline"),("beauty","craft"),("arrival","voyage"),("health","regimen"),("completion","building"),("joy","festival"),("truth","investigation"),("order","legislation"),("fruition","cultivation"),("harmony","tuning"),("victory","campaign"),("freedom","struggle"),("stillness","meditation"),("refuge","fortification"),("sweetness","fermentation"),("balance","training"),("destination","pilgrimage")],
    "8_intentional": [("plan","general"),("image","dreamer"),("fear","child"),("memory","widow"),("belief","skeptic"),("tune","singer"),("design","engineer"),("suspicion","detective"),("verdict","judge"),("scheme","conspirator"),("vision","prophet"),("hope","prisoner"),("sorrow","mourner"),("idea","inventor"),("argument","lawyer"),("lesson","teacher"),("poem","poet"),("strategy","chess-player"),("prayer","pilgrim"),("recipe","chef"),("longing","exile"),("worry","parent"),("forecast","meteorologist"),("riddle","sphinx")],
    "9_reflexive_reditio": [("fallacy","argument"),("assumption","proof"),("inconsistency","theory"),("flaw","reasoning"),("oversight","analysis"),("confusion","explanation"),("circularity","definition"),("contradiction","premise"),("mistake","calculation"),("blindspot","perception"),("distortion","memory"),("gap","logic"),("tension","judgment"),("self-deception","belief"),("uncertainty","estimate"),("misstep","derivation"),("inference","inference"),("judgment","judgment"),("assertion","denial"),("prejudice","assessment"),("paradox","reflection"),("slip","deduction"),("ambiguity","statement"),("doubt","certainty")],
}
for _m, _p in _EXTRA.items():
    CORPUS[_m] = CORPUS[_m] + _p

def sentences_control(seed=0):
    """Lexical control: keep X (and its mode label), replace Y with a random Y from the whole corpus.
    If mode geometry survives, it is driven by X (Phase 1) / noun identity, not the X-in-Y relation."""
    import random
    rng = random.Random(seed)
    allY = [y for ps in CORPUS.values() for _, y in ps]
    for mode, pairs in CORPUS.items():
        for x, _ in pairs:
            y = rng.choice(allY)
            yield mode, x, y, f"The {x} is in the {y}."
            yield mode + "__swap", y, x, f"The {y} is in the {x}."
