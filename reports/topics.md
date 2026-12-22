# Cụm chủ đề (HDBSCAN)

Sinh bởi `make topics`: t-SNE 2 chiều + HDBSCAN trên 127200 bài, encoder `minilm`, `min_cluster_size=382`, `min_samples=10`.

- Số cụm: **98**. Bài nhiễu khi tìm cụm: **30.7%**.
- Sau khi gán thêm bài gần tâm cụm: **90.9%** trong 127200 bài của chỉ mục có tên cụm.
- Kiểm tra bước gán: với bài HDBSCAN đã xếp cụm, tâm gần nhất trỏ về đúng cụm đó ở **78.1%** số bài.

Tên cụm là 3 từ khoá đặc trưng nhất, do máy ghép. Tỉ lệ là phần bài trong cụm mang nhãn chính đó.

| Cụm | Tên | Từ khoá | Số bài | Nhãn chính | Tỉ lệ |
|---|---|---|---|---|---|
| 83 | bush · kerry · president | bush, kerry, president, john, election, tax, presidential, democratic | 3791 | World | 68% |
| 34 | iraq · baghdad · iraqi | iraq, baghdad, iraqi, killed, hostage, fallujah, car, kidnapped | 3775 | World | 99% |
| 1 | darfur · sudan · region | darfur, sudan, region, ivory, african, sudanese, coast, annan | 2017 | World | 98% |
| 10 | russia · putin · ukraine | russia, putin, ukraine, russian, school, vladimir, chechen, president | 1463 | World | 97% |
| 69 | howard · australian · australia | howard, australian, australia, embassy, jakarta, indonesian, indonesia, ireland | 1378 | World | 97% |
| 68 | colombia · peru · police | colombia, peru, police, colombian, canadian, press, drug, rebels | 1313 | World | 86% |
| 54 | plane · tsunami · earthquake | plane, tsunami, earthquake, airport, crashed, crash, russian, bomb | 1276 | World | 83% |
| 77 | pakistan · qaeda · laden | pakistan, qaeda, laden, bin, guantanamo, pakistani, osama, military | 1268 | World | 98% |
| 36 | iraq · elections · iraqi | iraq, elections, iraqi, syria, lebanon, rumsfeld, allawi, january | 1090 | World | 99% |
| 6 | gaza · israeli · palestinian | gaza, israeli, palestinian, israel, palestinians, strip, killed, hamas | 1073 | World | 99% |
| 3 | iran · nuclear · uranium | iran, nuclear, uranium, tehran, enrichment, atomic, iranian, program | 1008 | World | 96% |
| 59 | china · taiwan · kong | china, taiwan, kong, hong, beijing, chen, trade, asean | 979 | World | 92% |
| 17 | korea · north · nuclear | korea, north, nuclear, korean, south, talks, seoul, powell | 881 | World | 95% |
| 76 | blair · british · tony | blair, british, tony, iraq, britain, minister, troops, prime | 837 | World | 96% |
| 7 | sharon · gaza · ariel | sharon, gaza, ariel, israeli, israel, prime, minister, palestinian | 788 | World | 100% |
| 8 | arafat · palestinian · yasser | arafat, palestinian, yasser, leader, palestinians, death, paris, ramallah | 770 | World | 100% |
| 37 | pakistan · kashmir · musharraf | pakistan, kashmir, musharraf, india, minister, pervez, prime, manmohan | 767 | World | 95% |
| 75 | afghan · afghanistan · karzai | afghan, afghanistan, karzai, kabul, hamid, election, taliban, presidential | 742 | World | 100% |
| 94 | hurricane · ivan · florida | hurricane, ivan, florida, frances, storm, charley, hurricanes, caribbean | 698 | World | 52% |
| 5 | turkey · european · union | turkey, european, union, membership, commission, talks, turkish, ankara | 539 | World | 91% |
| 53 | japan · typhoon · earthquake | japan, typhoon, earthquake, people, quake, tokyo, missing, northern | 516 | World | 95% |
| 15 | najaf · sadr · cleric | najaf, sadr, cleric, shrine, iraq, shiite, iraqi, shi | 429 | World | 100% |
| 27 | olympic · athens · gold | olympic, athens, gold, medal, olympics, games, greece, hamm | 3015 | Sports | 91% |
| 45 | eagles · season · redskins | eagles, season, redskins, nets, knicks, knee, game, chargers | 2973 | Sports | 99% |
| 42 | state · bowl · ranked | state, bowl, ranked, oklahoma, game, yards, college, virginia | 2797 | Sports | 99% |
| 22 | ryder · woods · golf | ryder, woods, golf, cup, tiger, singh, lead, championship | 2030 | Sports | 97% |
| 48 | sox · red · yankees | sox, red, yankees, boston, series, game, angels, schilling | 2030 | Sports | 96% |
| 23 | arsenal · chelsea · wenger | arsenal, chelsea, wenger, manchester, league, champions, united, ferguson | 1323 | Sports | 97% |
| 13 | federer · open · roddick | federer, open, roddick, hewitt, tennis, agassi, cup, henman | 1202 | Sports | 95% |
| 11 | formula · prix · grand | formula, prix, grand, schumacher, team, racing, race, ferrari | 1108 | Sports | 94% |
| 46 | points · nba · scored | points, nba, scored, rockets, pistons, night, cavaliers, lakers | 1076 | Sports | 99% |
| 47 | sox · mets · pedro | sox, mets, pedro, martinez, contract, red, diamondbacks, free | 1057 | Sports | 99% |
| 20 | boxing · heavyweight · klitschko | boxing, heavyweight, klitschko, breeders, caminiti, hopkins, hoya, fight | 994 | Sports | 87% |
| 24 | liverpool · newcastle · souness | liverpool, newcastle, souness, gerrard, benitez, league, graeme, charlton | 969 | Sports | 98% |
| 19 | test · australia · india | test, australia, india, cricket, zealand, day, tendulkar, wickets | 908 | Sports | 90% |
| 43 | coach · football · zook | coach, football, zook, spurrier, florida, university, meyer, head | 874 | Sports | 99% |
| 41 | astros · cardinals · houston | astros, cardinals, houston, dodgers, louis, clemens, series, game | 855 | Sports | 96% |
| 40 | cubs · braves · marlins | cubs, braves, marlins, atlanta, chicago, game, mets, inning | 793 | Sports | 97% |
| 44 | pacers · brawl · indiana | pacers, brawl, indiana, artest, nba, suspended, players, pistons | 719 | Sports | 98% |
| 39 | colts · packers · manning | colts, packers, manning, green, chiefs, favre, bay, indianapolis | 717 | Sports | 98% |
| 12 | open · sharapova · mauresmo | open, sharapova, mauresmo, serena, davenport, williams, final, wta | 712 | Sports | 98% |
| 26 | nascar · marathon · radcliffe | nascar, marathon, radcliffe, nextel, race, busch, earnhardt, paula | 704 | Sports | 94% |
| 16 | baseball · expos · washington | baseball, expos, washington, league, montreal, major, giambi, stadium | 656 | Sports | 93% |
| 33 | patriots · steelers · england | patriots, steelers, england, nfl, pittsburgh, brady, dillon, game | 605 | Sports | 98% |
| 21 | beckham · england · owen | beckham, england, owen, wales, eriksson, real, madrid, sven | 556 | Sports | 97% |
| 18 | england · indies · trophy | england, indies, trophy, pakistan, cricket, zimbabwe, champions, sri | 445 | Sports | 90% |
| 38 | nhl · players · lockout | nhl, players, lockout, hockey, league, season, association, owners | 443 | Sports | 98% |
| 82 | enron · fund · funds | enron, fund, funds, mutual, securities, executive, chief, citigroup | 3198 | Business | 90% |
| 70 | profit · quarter · earnings | profit, quarter, earnings, percent, quarterly, sales, loss, revenue | 2671 | Business | 89% |
| 55 | oil · prices · crude | oil, prices, crude, barrel, winter, supply, heating, futures | 2381 | Business | 91% |
| 49 | stocks · oil · prices | stocks, oil, prices, york, higher, investors, wall, lower | 2145 | Business | 89% |
| 85 | buy · cendant · mylan | buy, cendant, mylan, mondavi, corp, icahn, orbitz, travel | 1569 | Business | 88% |
| 58 | china · trade · wto | china, trade, wto, airbus, world, economy, imf, growth | 1407 | Business | 85% |
| 79 | bank · qantas · stake | bank, qantas, stake, america, canada, wmc, banknorth, zealand | 1270 | Business | 97% |
| 74 | ford · boeing · motors | ford, boeing, motors, airbus, jobs, sales, motor, volkswagen | 1247 | Business | 88% |
| 72 | airways · airlines · delta | airways, airlines, delta, pilots, bankruptcy, airline, air, lines | 1240 | Business | 98% |
| 81 | sales · mart · wal | sales, mart, wal, stores, retail, percent, retailer, store | 1198 | Business | 95% |
| 92 | holiday · ebay · shopping | holiday, ebay, shopping, christmas, toys, online, salvation, retailers | 1168 | Business | 65% |
| 91 | drug · vioxx · merck | drug, vioxx, merck, arthritis, heart, pfizer, drugs, fda | 1141 | Business | 86% |
| 2 | oracle · peoplesoft · takeover | oracle, peoplesoft, takeover, bid, software, hostile, corp, offer | 1123 | Business | 50% |
| 9 | dollar · euro · yen | dollar, euro, yen, greenspan, low, data, lows, reserve | 1025 | Business | 95% |
| 57 | rates · mortgage · rate | rates, mortgage, rate, reserve, fed, federal, orders, bank | 989 | Business | 98% |
| 56 | economy · consumer · jobless | economy, consumer, jobless, growth, economic, confidence, claims, unemployment | 880 | Business | 97% |
| 86 | wireless · cingular · warner | wireless, cingular, warner, telstra, time, telekom, billion, communications | 798 | Business | 76% |
| 51 | disney · eisner · ovitz | disney, eisner, ovitz, walt, michael, dreamworks, animation, china | 730 | Business | 53% |
| 65 | stewart · martha · radio | stewart, martha, radio, satellite, sirius, prison, stern, howard | 627 | Business | 70% |
| 4 | tokyo · stocks · nikkei | tokyo, stocks, nikkei, average, higher, shares, dollar, asian | 596 | Business | 91% |
| 80 | insurance · marsh · mclennan | insurance, marsh, mclennan, spitzer, attorney, broker, york, eliot | 567 | Business | 96% |
| 73 | alitalia · strike · unions | alitalia, strike, unions, workers, union, airline, attendants, airways | 553 | Business | 77% |
| 71 | google · ipo · public | google, ipo, public, shares, initial, offering, search, stock | 518 | Business | 59% |
| 0 | yukos · oil · russian | yukos, oil, russian, russia, tax, giant, moscow, gazprom | 470 | Business | 91% |
| 89 | mobile · nokia · phone | mobile, nokia, phone, phones, vodafone, wireless, blackberry, cell | 1715 | Sci/Tech | 80% |
| 64 | space · nasa · prize | space, nasa, prize, spaceshipone, genesis, earth, astronomers, rocket | 1714 | Sci/Tech | 95% |
| 14 | microsoft · windows · firefox | microsoft, windows, firefox, browser, mozilla, security, explorer, pack | 1599 | Sci/Tech | 99% |
| 50 | intel · amd · chip | intel, amd, chip, chips, processor, pentium, core, dual | 1565 | Sci/Tech | 74% |
| 88 | digital · internet · lcd | digital, internet, lcd, kodak, sony, web, camera, flat | 1487 | Sci/Tech | 80% |
| 35 | worm · virus · security | worm, virus, security, mail, trojan, viruses, users, symantec | 1471 | Sci/Tech | 98% |
| 52 | search · google · desktop | search, google, desktop, engine, yahoo, microsoft, aol, web | 1433 | Sci/Tech | 92% |
| 66 | game · nintendo · video | game, nintendo, video, games, halo, sony, playstation, xbox | 1428 | Sci/Tech | 92% |
| 60 | apple · ipod · music | apple, ipod, music, computer, player, digital, imac, sony | 1388 | Sci/Tech | 93% |
| 93 | stem · cloning · cells | stem, cloning, cells, cell, human, researchers, scientists, drug | 1278 | Sci/Tech | 65% |
| 90 | broadband · internet · voip | broadband, internet, voip, phone, wireless, verizon, fcc, service | 1267 | Sci/Tech | 82% |
| 32 | ibm · business · lenovo | ibm, business, lenovo, computer, software, personal, china, servers | 1128 | Sci/Tech | 79% |
| 28 | microsoft · software · antitrust | microsoft, software, antitrust, novell, european, windows, corp, code | 1040 | Sci/Tech | 67% |
| 61 | spam · microsoft · mail | spam, microsoft, mail, spammers, sender, internet, lawsuits, aol | 1022 | Sci/Tech | 90% |
| 62 | music · file · sharing | music, file, sharing, industry, peer, movie, piracy, lawsuits | 971 | Sci/Tech | 90% |
| 63 | nasa · mars · space | nasa, mars, space, shuttle, moon, rovers, water, agency | 874 | Sci/Tech | 97% |
| 31 | dell · hewlett · packard | dell, hewlett, packard, itanium, intel, grid, blade, servers | 851 | Sci/Tech | 90% |
| 67 | jobs · cut · outsourcing | jobs, cut, outsourcing, eds, tech, software, services, computer | 818 | Sci/Tech | 53% |
| 96 | warming · climate · arctic | warming, climate, arctic, global, change, emissions, pollution, greenhouse | 791 | Sci/Tech | 76% |
| 87 | nobel · science · robot | nobel, science, robot, prize, robots, evolution, language, museum | 789 | Sci/Tech | 71% |
| 30 | linux · source · open | linux, source, open, microsoft, ballmer, windows, software, operating | 773 | Sci/Tech | 96% |
| 78 | scientists · dna · human | scientists, dna, human, fossil, humans, species, ancient, genetic | 740 | Sci/Tech | 92% |
| 84 | palmone · treo · palmsource | palmone, treo, palmsource, briefly, roundup, plus, palm, handheld | 695 | Sci/Tech | 94% |
| 97 | species · bird · fish | species, bird, fish, birds, scientists, study, endangered, extinction | 655 | Sci/Tech | 92% |
| 95 | flu · bird · whales | flu, bird, whales, thailand, shark, wildlife, whale, species | 632 | Sci/Tech | 52% |
| 29 | sap · software · crm | sap, software, crm, jboss, source, services, web, enterprise | 573 | Sci/Tech | 93% |
| 25 | sun · microsystems · solaris | sun, microsystems, solaris, java, source, operating, open, microsoft | 458 | Sci/Tech | 95% |
