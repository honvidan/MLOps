# Cụm chủ đề (HDBSCAN)

Sinh bởi `make topics`: t-SNE 2 chiều + HDBSCAN trên 127200 bài, encoder `minilm`, `min_cluster_size=382`, `min_samples=10`.

- Số cụm: **95**. Bài nhiễu khi tìm cụm: **29.4%**.
- Sau khi gán thêm bài gần tâm cụm: **91.4%** trong 127200 bài của chỉ mục có tên cụm.
- Kiểm tra bước gán: với bài HDBSCAN đã xếp cụm, tâm gần nhất trỏ về đúng cụm đó ở **77.8%** số bài.

## Chủ đề lớn và chủ đề con

4 nhãn AG News là chủ đề lớn, mỗi cụm là chủ đề con của nhãn chiếm nhiều bài nhất trong cụm. Cụm có nhãn chính dưới 70% được đánh dấu *lẫn nhãn*.

| Chủ đề lớn | Số chủ đề con | Số bài | Cụm lẫn nhãn |
|---|---|---|---|
| World | 25 | 27702 | 1 |
| Sports | 24 | 29607 | 0 |
| Business | 23 | 30461 | 4 |
| Sci/Tech | 23 | 28455 | 3 |

## Danh sách cụm

Tên cụm là 3 từ khoá đặc trưng nhất, do máy ghép. Tỉ lệ là phần bài trong cụm mang nhãn chính đó.

| Cụm | Tên | Từ khoá | Số bài | Nhãn chính | Tỉ lệ |
|---|---|---|---|---|---|
| 80 | bush · kerry · president | bush, kerry, president, john, election, tax, presidential, democratic | 3657 | World | 68% (lẫn nhãn) |
| 7 | baghdad · iraq · iraqi | baghdad, iraq, iraqi, fallujah, killed, car, bomb, falluja | 1953 | World | 99% |
| 5 | darfur · sudan · region | darfur, sudan, region, ivory, african, sudanese, coast, rebels | 1681 | World | 98% |
| 6 | iraq · hostage · kidnapped | iraq, hostage, kidnapped, hostages, iraqi, baghdad, bigley, british | 1647 | World | 99% |
| 55 | japan · typhoon · earthquake | japan, typhoon, earthquake, people, plane, quake, philippines, missing | 1606 | World | 90% |
| 48 | china · taiwan · trade | china, taiwan, trade, kong, hong, beijing, chinese, chen | 1224 | World | 86% |
| 10 | iraq · elections · iraqi | iraq, elections, iraqi, syria, lebanon, rumsfeld, allawi, january | 1154 | World | 99% |
| 16 | russia · putin · ukraine | russia, putin, ukraine, russian, school, vladimir, chechen, beslan | 1154 | World | 96% |
| 75 | pakistan · qaeda · laden | pakistan, qaeda, laden, bin, guantanamo, pakistani, osama, ghraib | 1111 | World | 98% |
| 56 | thailand · thai · india | thailand, thai, india, kashmir, killed, people, police, indian | 1057 | World | 99% |
| 9 | gaza · israeli · palestinian | gaza, israeli, palestinian, israel, palestinians, strip, killed, hamas | 1046 | World | 99% |
| 2 | iran · nuclear · uranium | iran, nuclear, uranium, tehran, enrichment, atomic, missile, iranian | 1037 | World | 95% |
| 81 | colombia · peru · police | colombia, peru, police, colombian, canadian, press, court, taj | 995 | World | 87% |
| 77 | howard · australian · australia | howard, australian, australia, embassy, jakarta, indonesian, indonesia, john | 986 | World | 97% |
| 34 | korea · north · nuclear | korea, north, nuclear, korean, south, talks, seoul, powell | 872 | World | 95% |
| 76 | blair · british · tony | blair, british, tony, iraq, britain, minister, troops, prime | 840 | World | 96% |
| 14 | sharon · gaza · ariel | sharon, gaza, ariel, israeli, israel, prime, minister, palestinian | 788 | World | 100% |
| 15 | arafat · palestinian · yasser | arafat, palestinian, yasser, leader, palestinians, death, paris, ramallah | 771 | World | 100% |
| 72 | afghan · afghanistan · karzai | afghan, afghanistan, karzai, kabul, hamid, election, taliban, presidential | 742 | World | 100% |
| 11 | pakistan · kashmir · musharraf | pakistan, kashmir, musharraf, india, minister, pervez, prime, manmohan | 721 | World | 95% |
| 49 | thatcher · coup · guinea | thatcher, coup, guinea, chirac, equatorial, zimbabwe, plot, africa | 661 | World | 93% |
| 61 | venezuela · chavez · cuba | venezuela, chavez, cuba, hugo, president, mexico, castro, cuban | 545 | World | 80% |
| 3 | turkey · european · union | turkey, european, union, membership, commission, talks, turkish, ankara | 513 | World | 91% |
| 20 | milosevic · crimes · war | milosevic, crimes, war, nato, serb, slobodan, bosnian, bosnia | 512 | World | 98% |
| 8 | najaf · sadr · cleric | najaf, sadr, cleric, shrine, iraq, shiite, iraqi, shi | 429 | World | 100% |
| 36 | season · eagles · redskins | season, eagles, redskins, nets, knicks, bears, game, knee | 3150 | Sports | 99% |
| 39 | olympic · athens · gold | olympic, athens, gold, medal, olympics, games, greece, hamm | 3095 | Sports | 91% |
| 30 | state · bowl · ranked | state, bowl, ranked, oklahoma, yards, game, college, virginia | 2844 | Sports | 99% |
| 43 | sox · red · yankees | sox, red, yankees, boston, series, game, schilling, angels | 2052 | Sports | 96% |
| 40 | ryder · woods · golf | ryder, woods, golf, cup, tiger, singh, lead, championship | 1980 | Sports | 97% |
| 18 | test · australia · cricket | test, australia, cricket, india, england, day, trophy, zealand | 1631 | Sports | 91% |
| 24 | arsenal · chelsea · wenger | arsenal, chelsea, wenger, manchester, league, champions, united, ferguson | 1311 | Sports | 97% |
| 27 | federer · open · roddick | federer, open, roddick, hewitt, tennis, agassi, cup, henman | 1226 | Sports | 95% |
| 21 | formula · prix · grand | formula, prix, grand, schumacher, team, racing, race, ferrari | 1081 | Sports | 95% |
| 42 | mets · sox · pedro | mets, sox, pedro, martinez, contract, red, diamondbacks, free | 1067 | Sports | 99% |
| 19 | boxing · heavyweight · klitschko | boxing, heavyweight, klitschko, breeders, caminiti, hopkins, hoya, fight | 1036 | Sports | 87% |
| 35 | points · nba · scored | points, nba, scored, rockets, pistons, night, game, cavaliers | 1024 | Sports | 99% |
| 25 | liverpool · newcastle · souness | liverpool, newcastle, souness, gerrard, benitez, league, graeme, charlton | 961 | Sports | 98% |
| 38 | astros · cardinals · houston | astros, cardinals, houston, dodgers, louis, clemens, series, game | 870 | Sports | 96% |
| 31 | coach · football · zook | coach, football, zook, spurrier, florida, university, meyer, head | 838 | Sports | 99% |
| 29 | colts · packers · manning | colts, packers, manning, green, chiefs, favre, bay, indianapolis | 721 | Sports | 98% |
| 26 | open · sharapova · mauresmo | open, sharapova, mauresmo, serena, davenport, williams, final, wta | 708 | Sports | 98% |
| 12 | baseball · expos · washington | baseball, expos, washington, league, montreal, major, giambi, stadium | 697 | Sports | 93% |
| 32 | pacers · brawl · indiana | pacers, brawl, indiana, artest, nba, suspended, players, pistons | 695 | Sports | 98% |
| 37 | cubs · braves · marlins | cubs, braves, marlins, chicago, atlanta, game, run, mets | 620 | Sports | 96% |
| 17 | patriots · steelers · england | patriots, steelers, england, nfl, pittsburgh, brady, dillon, game | 603 | Sports | 98% |
| 22 | beckham · england · owen | beckham, england, owen, wales, eriksson, real, madrid, sven | 515 | Sports | 97% |
| 33 | nascar · nextel · busch | nascar, nextel, busch, earnhardt, cup, race, chase, speedway | 455 | Sports | 97% |
| 23 | nhl · players · lockout | nhl, players, lockout, hockey, league, season, association, owners | 427 | Sports | 98% |
| 90 | drug · vioxx · merck | drug, vioxx, merck, heart, drugs, arthritis, fda, study | 3288 | Business | 45% (lẫn nhãn) |
| 82 | profit · quarter · earnings | profit, quarter, earnings, percent, quarterly, sales, loss, posted | 3020 | Business | 90% |
| 58 | oil · prices · crude | oil, prices, crude, barrel, winter, supply, heating, futures | 2328 | Business | 90% |
| 62 | airlines · airways · delta | airlines, airways, delta, air, bankruptcy, pilots, airline, union | 2150 | Business | 92% |
| 87 | enron · executive · chief | enron, executive, chief, ceo, settle, pay, fraud, associates | 2066 | Business | 88% |
| 64 | bank · qantas · australia | bank, qantas, australia, stake, zealand, australian, canada, america | 1775 | Business | 98% |
| 71 | stocks · oil · prices | stocks, oil, prices, york, higher, investors, wall, lower | 1708 | Business | 88% |
| 84 | jobs · corp · cut | jobs, corp, cut, cendant, buy, eds, mondavi, orbitz | 1671 | Business | 81% |
| 86 | fund · citigroup · funds | fund, citigroup, funds, mutual, sec, securities, exchange, commission | 1387 | Business | 94% |
| 89 | holiday · ebay · shopping | holiday, ebay, shopping, online, christmas, toys, salvation, retailers | 1331 | Business | 70% (lẫn nhãn) |
| 54 | rates · consumer · rate | rates, consumer, rate, mortgage, prices, inflation, reserve, august | 1159 | Business | 97% |
| 1 | oracle · peoplesoft · takeover | oracle, peoplesoft, takeover, bid, software, hostile, corp, offer | 1122 | Business | 50% (lẫn nhãn) |
| 13 | dollar · euro · yen | dollar, euro, yen, greenspan, low, data, lows, reserve | 1017 | Business | 95% |
| 57 | china · imf · debt | china, imf, debt, growth, economy, economic, monetary, fund | 990 | Business | 83% |
| 59 | economy · jobless · growth | economy, jobless, growth, economic, claims, unemployment, spending, rate | 793 | Business | 97% |
| 85 | ford · motors · motor | ford, motors, motor, sales, general, volkswagen, daimlerchrysler, car | 773 | Business | 86% |
| 78 | sales · mart · wal | sales, mart, wal, stores, retail, percent, retailer, store | 757 | Business | 95% |
| 4 | tokyo · stocks · nikkei | tokyo, stocks, nikkei, average, higher, shares, dollar, asian | 593 | Business | 91% |
| 70 | stewart · martha · radio | stewart, martha, radio, satellite, sirius, prison, stern, howard | 541 | Business | 75% |
| 83 | google · ipo · public | google, ipo, public, shares, initial, offering, search, stock | 519 | Business | 59% (lẫn nhãn) |
| 63 | alitalia · trade · airbus | alitalia, trade, airbus, wto, boeing, subsidies, european, union | 515 | Business | 93% |
| 88 | insurance · marsh · spitzer | insurance, marsh, spitzer, mclennan, attorney, broker, york, eliot | 488 | Business | 97% |
| 0 | yukos · oil · russian | yukos, oil, russian, russia, tax, giant, moscow, gazprom | 470 | Business | 91% |
| 91 | hurricane · flu · warming | hurricane, flu, warming, ivan, bird, climate, florida, species | 3591 | Sci/Tech | 53% (lẫn nhãn) |
| 93 | wireless · phone · internet | wireless, phone, internet, broadband, cingular, voip, verizon, fcc | 2377 | Sci/Tech | 69% (lẫn nhãn) |
| 44 | intel · amd · chip | intel, amd, chip, chips, semiconductor, processor, pentium, core | 1676 | Sci/Tech | 74% |
| 74 | space · prize · spaceshipone | space, prize, spaceshipone, astronomers, rocket, earth, flight, planets | 1462 | Sci/Tech | 95% |
| 65 | search · google · desktop | search, google, desktop, engine, yahoo, microsoft, aol, msn | 1444 | Sci/Tech | 93% |
| 94 | mobile · nokia · phone | mobile, nokia, phone, vodafone, wireless, blackberry, docomo, phones | 1442 | Sci/Tech | 79% |
| 60 | game · nintendo · video | game, nintendo, video, games, halo, sony, playstation, xbox | 1431 | Sci/Tech | 92% |
| 67 | apple · ipod · music | apple, ipod, music, computer, player, digital, imac, sony | 1422 | Sci/Tech | 93% |
| 68 | music · file · sharing | music, file, sharing, piracy, industry, peer, internet, movie | 1340 | Sci/Tech | 89% |
| 66 | security · phishing · trojan | security, phishing, trojan, symantec, virus, online, internet, mcafee | 1237 | Sci/Tech | 96% |
| 47 | microsoft · software · antitrust | microsoft, software, antitrust, novell, european, windows, corp, patent | 1164 | Sci/Tech | 69% (lẫn nhãn) |
| 73 | nasa · space · mars | nasa, space, mars, shuttle, moon, mission, rovers, water | 1157 | Sci/Tech | 97% |
| 41 | microsoft · firefox · browser | microsoft, firefox, browser, windows, mozilla, security, explorer, internet | 1156 | Sci/Tech | 99% |
| 92 | lcd · web · flat | lcd, web, flat, digital, electronics, internet, technology, television | 1152 | Sci/Tech | 86% |
| 46 | ibm · business · lenovo | ibm, business, lenovo, computer, personal, china, software, servers | 1102 | Sci/Tech | 78% |
| 51 | microsoft · palmone · treo | microsoft, palmone, treo, media, digital, palmsource, center, palm | 836 | Sci/Tech | 87% |
| 50 | storage · emc · ibm | storage, emc, ibm, briefly, roundup, plus, memory, hitachi | 775 | Sci/Tech | 96% |
| 53 | linux · source · open | linux, source, open, microsoft, ballmer, windows, software, operating | 756 | Sci/Tech | 96% |
| 45 | dell · hewlett · packard | dell, hewlett, packard, itanium, intel, blade, servers, server | 704 | Sci/Tech | 89% |
| 52 | sap · software · crm | sap, software, crm, jboss, services, web, enterprise, source | 621 | Sci/Tech | 93% |
| 69 | spam · microsoft · mail | spam, microsoft, mail, sender, spammers, lawsuits, aol, internet | 593 | Sci/Tech | 91% |
| 79 | fossil · species · humans | fossil, species, humans, ancient, human, scientists, discovered, dinosaur | 557 | Sci/Tech | 94% |
| 28 | sun · microsystems · solaris | sun, microsystems, solaris, java, source, operating, open, microsoft | 460 | Sci/Tech | 95% |
