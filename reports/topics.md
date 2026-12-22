# Cụm chủ đề (HDBSCAN)

Sinh bởi `make topics`: t-SNE 2 chiều + HDBSCAN trên 12000 bài, encoder `minilm`, `min_cluster_size=50`, `min_samples=10`.

- Số cụm: **49**. Bài nhiễu trong mẫu: **27.0%**.
- Gán được **77.9%** trong 127200 bài của chỉ mục về một cụm.
- Bước gán theo tâm cụm trả lại đúng cụm HDBSCAN cho **85.2%** số bài đã thuộc cụm trong mẫu.

Tên cụm là 3 từ khoá đặc trưng nhất, do máy ghép. Cột cuối là tỉ lệ bài trong cụm mang nhãn chính đó.

| Cụm | Tên | Từ khoá | Số bài | Nhãn chính | Tỉ lệ |
|---|---|---|---|---|---|
| 20 | iraq · baghdad · iraqi | iraq, baghdad, iraqi, killed, forces, hostage, bomb, fallujah | 6368 | World | 98% |
| 36 | bush · kerry · president | bush, kerry, president, hurricane, john, florida, election, haiti | 3339 | World | 66% |
| 5 | palestinian · gaza · israeli | palestinian, gaza, israeli, arafat, israel, sharon, yasser, palestinians | 2593 | World | 99% |
| 16 | blair · minister · pakistan | blair, minister, pakistan, prime, india, tony, musharraf, kashmir | 2456 | World | 93% |
| 9 | darfur · sudan · region | darfur, sudan, region, ivory, african, annan, peace, coast | 2034 | World | 95% |
| 21 | korea · north · china | korea, north, china, nuclear, taiwan, talks, korean, south | 1497 | World | 89% |
| 23 | russia · russian · school | russia, russian, school, putin, beslan, chechen, chechnya, siege | 1266 | World | 97% |
| 14 | iran · nuclear · enrichment | iran, nuclear, enrichment, uranium, tehran, atomic, iranian, program | 908 | World | 96% |
| 22 | pitcairn · colombia · colombian | pitcairn, colombia, colombian, sex, island, charges, police, abuse | 824 | World | 96% |
| 30 | typhoon · earthquake · japan | typhoon, earthquake, japan, people, strong, missing, philippines, landslides | 766 | World | 91% |
| 17 | iraq · elections · allawi | iraq, elections, allawi, iraqi, interim, prime, minister, jan | 469 | World | 98% |
| 3 | game · season · coach | game, season, coach, points, miami, night, nba, football | 9272 | Sports | 99% |
| 1 | sox · red · yankees | sox, red, yankees, baseball, league, series, astros, boston | 5205 | Sports | 97% |
| 11 | olympic · gold · athens | olympic, gold, athens, olympics, medal, open, final, tennis | 4448 | Sports | 93% |
| 6 | arsenal · champions · league | arsenal, champions, league, manchester, real, chelsea, madrid, manager | 3519 | Sports | 97% |
| 12 | formula · race · prix | formula, race, prix, grand, racing, nascar, driver, cup | 1938 | Sports | 96% |
| 10 | singh · woods · ryder | singh, woods, ryder, tiger, pga, golf, vijay, lead | 1821 | Sports | 98% |
| 7 | australia · test · cricket | australia, test, cricket, england, india, trophy, day, champions | 1299 | Sports | 90% |
| 2 | nhl · hockey · players | nhl, hockey, players, canada, league, lockout, cup, toronto | 633 | Sports | 96% |
| 37 | profit · sales · quarter | profit, sales, quarter, earnings, percent, quarterly, mart, wal | 4370 | Business | 94% |
| 41 | fannie · insurance · mae | fannie, insurance, mae, enron, securities, fraud, settle, sec | 3630 | Business | 90% |
| 48 | buy · corp · billion | buy, corp, billion, million, deal, cash, news, company | 2948 | Business | 84% |
| 34 | consumer · economy · rates | consumer, economy, rates, growth, rate, economic, october, prices | 2478 | Business | 94% |
| 13 | oil · prices · crude | oil, prices, crude, barrel, opec, supply, winter, record | 1934 | Business | 91% |
| 33 | airways · delta · airlines | airways, delta, airlines, air, pilots, bankruptcy, airline, lines | 1746 | Business | 95% |
| 38 | drug · merck · vioxx | drug, merck, vioxx, arthritis, drugs, fda, pfizer, flu | 1697 | Business | 68% |
| 32 | jobs · cut · workers | jobs, cut, workers, nortel, plans, volkswagen, cuts, daimlerchrysler | 1570 | Business | 73% |
| 24 | stocks · oil · prices | stocks, oil, prices, higher, york, investors, stock, wall | 1528 | Business | 90% |
| 35 | dollar · euro · lows | dollar, euro, lows, yen, data, record, low, london | 695 | Business | 94% |
| 28 | china · chinese · economy | china, chinese, economy, textile, currency, bhp, argentina, noranda | 694 | Business | 81% |
| 25 | tokyo · stocks · nikkei | tokyo, stocks, nikkei, japanese, japan, average, exporters, yen | 516 | Business | 87% |
| 4 | stewart · radio · martha | stewart, radio, martha, satellite, prison, stern, sirius, howard | 492 | Business | 57% |
| 26 | google · ipo · public | google, ipo, public, shares, initial, search, offering, stock | 492 | Business | 54% |
| 47 | wireless · phone · mobile | wireless, phone, mobile, nokia, internet, broadband, cisco, communications | 3533 | Sci/Tech | 75% |
| 31 | space · nasa · spacecraft | space, nasa, spacecraft, mars, moon, earth, station, mission | 2652 | Sci/Tech | 96% |
| 39 | species · arctic · warming | species, arctic, warming, climate, human, scientists, study, bird | 2260 | Sci/Tech | 87% |
| 40 | ibm · supercomputer · business | ibm, supercomputer, business, server, software, storage, servers, lenovo | 1918 | Sci/Tech | 92% |
| 45 | security · worm · virus | security, worm, virus, phishing, spyware, viruses, internet, trojan | 1556 | Sci/Tech | 97% |
| 43 | intel · amd · chip | intel, amd, chip, processor, chips, core, processors, dual | 1540 | Sci/Tech | 92% |
| 0 | game · video · nintendo | game, video, nintendo, games, halo, sony, gaming, psp | 1382 | Sci/Tech | 91% |
| 44 | microsoft · spam · mail | microsoft, spam, mail, software, spammers, antitrust, lycos, anti | 1345 | Sci/Tech | 81% |
| 15 | microsoft · digital · media | microsoft, digital, media, center, tivo, gates, entertainment, sony | 1267 | Sci/Tech | 91% |
| 19 | apple · ipod · music | apple, ipod, music, itunes, imac, digital, computer, player | 1120 | Sci/Tech | 97% |
| 27 | search · google · yahoo | search, google, yahoo, engine, web, desktop, amazon, libraries | 1078 | Sci/Tech | 87% |
| 18 | music · file · sharing | music, file, sharing, copyright, court, industry, kazaa, napster | 962 | Sci/Tech | 90% |
| 46 | microsoft · windows · security | microsoft, windows, security, pack, patch, service, server, longhorn | 943 | Sci/Tech | 99% |
| 8 | peoplesoft · oracle · bid | peoplesoft, oracle, bid, takeover, hostile, offer, software, rival | 868 | Sci/Tech | 54% |
| 42 | linux · novell · source | linux, novell, source, open, software, desktop, windows, ballmer | 800 | Sci/Tech | 95% |
| 29 | browser · mozilla · firefox | browser, mozilla, firefox, explorer, internet, microsoft, web, netscape | 469 | Sci/Tech | 99% |
