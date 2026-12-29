"""Real facts: country, region, capital, other cities; and element symbols."""

COUNTRIES = [line.split("|") for line in """
France|europe|Paris|Marseille,Lyon,Toulouse,Bordeaux
Germany|europe|Berlin|Munich,Hamburg,Frankfurt,Cologne
Italy|europe|Rome|Milan,Naples,Turin,Venice
Spain|europe|Madrid|Barcelona,Seville,Valencia,Bilbao
Portugal|europe|Lisbon|Porto,Braga
Poland|europe|Warsaw|Krakow,Gdansk,Wroclaw
Greece|europe|Athens|Thessaloniki,Patras
Austria|europe|Vienna|Salzburg,Graz,Innsbruck
Hungary|europe|Budapest|Debrecen,Szeged
Sweden|europe|Stockholm|Gothenburg,Malmo,Uppsala
Norway|europe|Oslo|Bergen,Trondheim,Stavanger
Denmark|europe|Copenhagen|Aarhus,Odense
Finland|europe|Helsinki|Tampere,Turku
Ireland|europe|Dublin|Cork,Galway,Limerick
Belgium|europe|Brussels|Antwerp,Ghent,Bruges
Switzerland|europe|Bern|Zurich,Geneva,Basel
Romania|europe|Bucharest|Timisoara,Constanta
Bulgaria|europe|Sofia|Plovdiv,Varna
Serbia|europe|Belgrade|Novi Sad,Nis
Croatia|europe|Zagreb|Split,Dubrovnik
Ukraine|europe|Kyiv|Lviv,Odesa,Kharkiv
Russia|europe|Moscow|Saint Petersburg,Novosibirsk,Vladivostok
Slovenia|europe|Ljubljana|Maribor
Slovakia|europe|Bratislava|Kosice
Latvia|europe|Riga|Daugavpils
Lithuania|europe|Vilnius|Kaunas,Klaipeda
Estonia|europe|Tallinn|Tartu
Iceland|europe|Reykjavik|Akureyri
Albania|europe|Tirana|Durres
Belarus|europe|Minsk|Brest,Gomel
England|europe|London|Manchester,Liverpool,Leeds,Bristol
Scotland|europe|Edinburgh|Glasgow,Aberdeen,Dundee
Wales|europe|Cardiff|Swansea,Newport
Japan|asia|Tokyo|Osaka,Kyoto,Nagoya,Hiroshima
China|asia|Beijing|Shanghai,Guangzhou,Shenzhen,Chengdu
India|asia|New Delhi|Mumbai,Chennai,Kolkata,Bangalore
Pakistan|asia|Islamabad|Karachi,Lahore,Peshawar
Bangladesh|asia|Dhaka|Chittagong,Sylhet
Nepal|asia|Kathmandu|Pokhara
Thailand|asia|Bangkok|Chiang Mai,Phuket
Vietnam|asia|Hanoi|Ho Chi Minh City,Da Nang,Hue
Cambodia|asia|Phnom Penh|Siem Reap,Battambang
Laos|asia|Vientiane|Luang Prabang
Malaysia|asia|Kuala Lumpur|Ipoh,Malacca
Philippines|asia|Manila|Cebu City,Davao
South Korea|asia|Seoul|Busan,Incheon,Daegu
North Korea|asia|Pyongyang|Hamhung
Mongolia|asia|Ulaanbaatar|Erdenet
Turkey|asia|Ankara|Istanbul,Izmir,Antalya
Iran|asia|Tehran|Isfahan,Shiraz,Tabriz
Iraq|asia|Baghdad|Basra,Mosul,Erbil
Syria|asia|Damascus|Aleppo,Homs
Saudi Arabia|asia|Riyadh|Jeddah,Mecca,Medina
Jordan|asia|Amman|Aqaba,Irbid
Lebanon|asia|Beirut|Sidon,Tyre
Afghanistan|asia|Kabul|Kandahar,Herat
Uzbekistan|asia|Tashkent|Samarkand,Bukhara
Azerbaijan|asia|Baku|Ganja
Armenia|asia|Yerevan|Gyumri
Qatar|asia|Doha|Al Khor
Oman|asia|Muscat|Salalah,Sohar
Egypt|africa|Cairo|Alexandria,Luxor,Aswan
Morocco|africa|Rabat|Casablanca,Marrakesh,Fez
Kenya|africa|Nairobi|Mombasa,Kisumu
Ethiopia|africa|Addis Ababa|Dire Dawa,Gondar
Nigeria|africa|Abuja|Lagos,Kano,Ibadan
Ghana|africa|Accra|Kumasi,Tamale
Senegal|africa|Dakar|Saint-Louis,Touba
Uganda|africa|Kampala|Entebbe,Jinja
Rwanda|africa|Kigali|Butare
Sudan|africa|Khartoum|Port Sudan,Omdurman
Zimbabwe|africa|Harare|Bulawayo
Zambia|africa|Lusaka|Livingstone,Ndola
Angola|africa|Luanda|Benguela,Lobito
Mozambique|africa|Maputo|Beira,Nampula
Libya|africa|Tripoli|Benghazi,Misrata
Mali|africa|Bamako|Timbuktu,Gao
Somalia|africa|Mogadishu|Hargeisa,Kismayo
Madagascar|africa|Antananarivo|Toamasina
Cameroon|africa|Yaounde|Douala
Canada|america|Ottawa|Toronto,Vancouver,Montreal,Calgary
the United States|america|Washington|Chicago,Houston,Seattle,Boston
Cuba|america|Havana|Santiago de Cuba
Jamaica|america|Kingston|Montego Bay
Brazil|america|Brasilia|Sao Paulo,Rio de Janeiro,Salvador
Argentina|america|Buenos Aires|Rosario,Mendoza
Chile|america|Santiago|Valparaiso,Antofagasta
Peru|america|Lima|Cusco,Arequipa
Colombia|america|Bogota|Medellin,Cali,Cartagena
Venezuela|america|Caracas|Maracaibo
Ecuador|america|Quito|Guayaquil,Cuenca
Uruguay|america|Montevideo|Salto
Paraguay|america|Asuncion|Encarnacion
Honduras|america|Tegucigalpa|San Pedro Sula
Nicaragua|america|Managua|Granada
Australia|oceania|Canberra|Sydney,Melbourne,Brisbane,Perth
New Zealand|oceania|Wellington|Auckland,Christchurch,Dunedin
Fiji|oceania|Suva|Nadi
Papua New Guinea|oceania|Port Moresby|Lae
""".strip().splitlines()]

ELEMENTS = [pair.split(":") for pair in """
hydrogen:H helium:He lithium:Li beryllium:Be boron:B carbon:C nitrogen:N oxygen:O fluorine:F neon:Ne sodium:Na
magnesium:Mg aluminum:Al silicon:Si phosphorus:P sulfur:S chlorine:Cl argon:Ar potassium:K calcium:Ca titanium:Ti
vanadium:V chromium:Cr manganese:Mn iron:Fe cobalt:Co nickel:Ni copper:Cu zinc:Zn gallium:Ga germanium:Ge
arsenic:As selenium:Se bromine:Br krypton:Kr rubidium:Rb strontium:Sr yttrium:Y zirconium:Zr niobium:Nb
molybdenum:Mo palladium:Pd silver:Ag cadmium:Cd indium:In tin:Sn antimony:Sb tellurium:Te iodine:I xenon:Xe
cesium:Cs barium:Ba tungsten:W platinum:Pt gold:Au mercury:Hg lead:Pb bismuth:Bi radon:Rn radium:Ra
thorium:Th uranium:U plutonium:Pu
""".split()]
