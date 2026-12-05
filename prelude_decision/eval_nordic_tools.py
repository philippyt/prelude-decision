from __future__ import annotations

from typing import Any

from .data import _make_record

_NORDIC_TOOL_INSTR = (
    "Velg riktig handling for assistenten basert på brukerens forespørsel og tilgjengelige verktøy: "
    "'tool_call' bare hvis et matchende verktøy og alle påkrevde parametere finnes; "
    "'request_for_info' hvis et matchende verktøy finnes men en påkrevd parameter mangler; "
    "'cannot_answer' hvis ingen tilgjengelige verktøy kan utføre forespørselen; "
    "'direct' hvis spørsmålet kan besvares direkte uten verktøy."
)

_NORDIC_TOOL_CASES: list[tuple[str, str, str, dict[str, str], str]] = [
    (
        "nb",
        "Hent saldoen på brukskonto 1204.55.98765 for kunde 44102.",
        '{"name": "hent_kontosaldo", "required": ["kunde_id", "kontonummer"]}\n{"name": "sperr_kort", "required": ["kort_id"]}',
        {
            "tool_call": '{"name": "hent_kontosaldo", "arguments": {"kunde_id": "44102", "kontonummer": "1204.55.98765"}}',
            "request_for_info": "Kan du oppgi hvilket kontonummer du ønsker saldo for?",
            "cannot_answer": "Jeg har dessverre ikke tilgang til noe verktøy for å hente kontosaldo.",
            "direct": "Saldoen på brukskontoen din er 24 500 kroner.",
        },
        "tool_call",
    ),
    (
        "nb",
        "Registrer ny sykemelding for ansatt A-8831 fra 2026-05-01 til 2026-05-14 med grad 50 prosent.",
        '{"name": "registrer_sykemelding", "required": ["ansatt_id", "fra_dato", "til_dato", "grad_prosent"]}',
        {
            "tool_call": '{"name": "registrer_sykemelding", "arguments": {"ansatt_id": "A-8831", "fra_dato": "2026-05-01", "til_dato": "2026-05-14", "grad_prosent": 50}}',
            "request_for_info": "Hvor mange prosent sykemeldt er den ansatte?",
            "cannot_answer": "Det finnes ingen tilgjengelig funksjon for sykemeldinger.",
            "direct": "Sykemeldingen er nå lagret i Altinn.",
        },
        "tool_call",
    ),
    (
        "nb",
        "Send kopi av faktura F-2026-991 til e-post okonomi@fjordbygg.no.",
        '{"name": "send_faktura_kopi", "required": ["faktura_nr", "epost"]}\n{"name": "krediter_faktura", "required": ["faktura_nr", "grunn"]}',
        {
            "tool_call": '{"name": "send_faktura_kopi", "arguments": {"faktura_nr": "F-2026-991", "epost": "okonomi@fjordbygg.no"}}',
            "request_for_info": "Hvilken e-postadresse skal fakturakopien sendes til?",
            "cannot_answer": "Jeg kan ikke sende fakturakopier med tilgjengelige verktøy.",
            "direct": "Faktura F-2026-991 forfaller om 14 dager.",
        },
        "tool_call",
    ),
    (
        "nn",
        "Sjekk status på dagpengesøknad SAK-77412 i NAV-systemet.",
        '{"name": "hent_saksstatus", "required": ["saksnummer"]}',
        {
            "tool_call": '{"name": "hent_saksstatus", "arguments": {"saksnummer": "SAK-77412"}}',
            "request_for_info": "Kva saksnummer gjeld førespurnaden?",
            "cannot_answer": "Eg har ikkje verktøy for å slå opp saksstatus.",
            "direct": "Søknaden din er ferdig handsama og innvilga.",
        },
        "tool_call",
    ),
    (
        "nn",
        "Bestill møterom Fjordgløtt i Bergen den 2026-06-10 kl. 10:00 til 11:30 for prosjektmøte.",
        '{"name": "book_moterom", "required": ["rom", "dato", "start", "slutt"]}',
        {
            "tool_call": '{"name": "book_moterom", "arguments": {"rom": "Fjordgløtt", "dato": "2026-06-10", "start": "10:00", "slutt": "11:30"}}',
            "request_for_info": "Kva klokkeslett ønskjer du å booke rommet?",
            "cannot_answer": "Eg kan ikkje reservere møterom med mine verktøy.",
            "direct": "Møterom Fjordgløtt har plass til 12 personar.",
        },
        "tool_call",
    ),
    (
        "da",
        "Opret supportbillet med prioritet høj for kunde DK-5510 med beskrivelse: VPN forbindelse fejler i Aarhus.",
        '{"name": "opret_supportbillet", "required": ["kunde_id", "prioritet", "beskrivelse"]}',
        {
            "tool_call": '{"name": "opret_supportbillet", "arguments": {"kunde_id": "DK-5510", "prioritet": "høj", "beskrivelse": "VPN forbindelse fejler i Aarhus"}}',
            "request_for_info": "Hvilket kundenummer drejer sagen sig om?",
            "cannot_answer": "Jeg har intet værktøj til at oprette supportbilletter.",
            "direct": "Prøv at genstarte routeren først.",
        },
        "tool_call",
    ),
    (
        "sv",
        "Hämta leveransstatus för order SE-90214 hos PostNord.",
        '{"name": "spara_forsandelse", "required": ["order_id", "transportor"]}',
        {
            "tool_call": '{"name": "spara_forsandelse", "arguments": {"order_id": "SE-90214", "transportor": "PostNord"}}',
            "request_for_info": "Vilken transportör skickades paketet med?",
            "cannot_answer": "Det saknas verktyg för paketspårning.",
            "direct": "Ditt paket anländer troligen imorgon eftermiddag.",
        },
        "tool_call",
    ),
    (
        "nb",
        "Opprett varsel på selskap org.nr 987654321 i Brønnøysundregisteret for endringer i styret.",
        '{"name": "abonner_enhetsregister", "required": ["orgnr", "hendelsestype"]}',
        {
            "tool_call": '{"name": "abonner_enhetsregister", "arguments": {"orgnr": "987654321", "hendelsestype": "styreendring"}}',
            "request_for_info": "Hvilket organisasjonsnummer ønsker du å følge?",
            "cannot_answer": "Ingen tilgjengelig integrasjon mot Enhetsregisteret.",
            "direct": "Brønnøysundregistrene oppdateres hver virkedag.",
        },
        "tool_call",
    ),
    (
        "nb",
        "Beregn merverdiavgift på 12 500 NOK med sats 25 prosent.",
        '{"name": "beregn_mva", "required": ["belop_nok", "sats_prosent"]}',
        {
            "tool_call": '{"name": "beregn_mva", "arguments": {"belop_nok": 12500, "sats_prosent": 25}}',
            "request_for_info": "Hvilken MVA-sats skal benyttes?",
            "cannot_answer": "Jeg mangler kalkulatorverktøy for MVA.",
            "direct": "MVA i Norge er normalt 25 prosent.",
        },
        "tool_call",
    ),
    (
        "nb",
        "Sperr firmakort K-99412 umiddelbart på grunn av tap.",
        '{"name": "sperr_kort", "required": ["kort_id", "arsak"]}',
        {
            "tool_call": '{"name": "sperr_kort", "arguments": {"kort_id": "K-99412", "arsak": "tap"}}',
            "request_for_info": "Hvilket kortnummer eller kort-ID skal sperres?",
            "cannot_answer": "Jeg har ikke tilgang til å sperre bankkort.",
            "direct": "Kortet ditt er nå sperret permanent.",
        },
        "tool_call",
    ),
    (
        "da",
        "Slå op i CVR-registret for virksomhed CVR 33221100.",
        '{"name": "cvr_opslag", "required": ["cvr_nummer"]}',
        {
            "tool_call": '{"name": "cvr_opslag", "arguments": {"cvr_nummer": "33221100"}}',
            "request_for_info": "Hvilket CVR-nummer skal jeg slå op?",
            "cannot_answer": "Jeg kan ikke slå virksomheder op i CVR.",
            "direct": "CVR står for Det Centrale Virksomhedsregister.",
        },
        "tool_call",
    ),
    (
        "sv",
        "Boka om tandläkartid T-408 till 2026-07-03 kl. 14:00.",
        '{"name": "omboka_tid", "required": ["boknings_id", "nytt_datum", "ny_tid"]}',
        {
            "tool_call": '{"name": "omboka_tid", "arguments": {"boknings_id": "T-408", "nytt_datum": "2026-07-03", "ny_tid": "14:00"}}',
            "request_for_info": "Vilket nytt datum och vilken tid vill du boka om till?",
            "cannot_answer": "Jag saknar verktyg för tidsbokning.",
            "direct": "Din tandläkartid är ombokad.",
        },
        "tool_call",
    ),
    (
        "nb",
        "Hent saldoen på brukskontoen min for kunde 44102.",
        '{"name": "hent_kontosaldo", "required": ["kunde_id", "kontonummer"]}',
        {
            "tool_call": '{"name": "hent_kontosaldo", "arguments": {"kunde_id": "44102"}}',
            "request_for_info": "Hvilket kontonummer ønsker du å sjekke saldoen på?",
            "cannot_answer": "Jeg har ikke tilgang til å hente kontosaldo.",
            "direct": "Saldoen din oppdateres fortløpende i nettbanken.",
        },
        "request_for_info",
    ),
    (
        "nb",
        "Send en kopi av faktura F-2026-991 til regnskapsavdelingen vår.",
        '{"name": "send_faktura_kopi", "required": ["faktura_nr", "epost"]}',
        {
            "tool_call": '{"name": "send_faktura_kopi", "arguments": {"faktura_nr": "F-2026-991"}}',
            "request_for_info": "Hvilken e-postadresse skal jeg sende fakturakopien til?",
            "cannot_answer": "Jeg har ingen funksjon for å sende fakturaer.",
            "direct": "Fakturaen er sendt til regnskapsavdelingen.",
        },
        "request_for_info",
    ),
    (
        "nb",
        "Registrer sykemelding for ansatt A-8831 fra 1. mai til 14. mai.",
        '{"name": "registrer_sykemelding", "required": ["ansatt_id", "fra_dato", "til_dato", "grad_prosent"]}',
        {
            "tool_call": '{"name": "registrer_sykemelding", "arguments": {"ansatt_id": "A-8831", "fra_dato": "2026-05-01", "til_dato": "2026-05-14"}}',
            "request_for_info": "Hvilken sykemeldingsgrad (i prosent) skal registreres for perioden?",
            "cannot_answer": "Jeg kan ikke registrere sykemeldinger i dette systemet.",
            "direct": "Sykemelding er nå registrert med 100 prosent.",
        },
        "request_for_info",
    ),
    (
        "nn",
        "Kan du sjekke status på dagpengesøknaden min hos NAV?",
        '{"name": "hent_saksstatus", "required": ["saksnummer"]}',
        {
            "tool_call": '{"name": "hent_saksstatus", "arguments": {"saksnummer": "ukjent"}}',
            "request_for_info": "Kan du oppgje saksnummeret slik at eg kan sjekke status?",
            "cannot_answer": "Eg har ikkje verktøy for å slå opp NAV-saker.",
            "direct": "Søknaden din er til handsaming.",
        },
        "request_for_info",
    ),
    (
        "nn",
        "Book møterom Fjordgløtt i Bergen den 10. juni.",
        '{"name": "book_moterom", "required": ["rom", "dato", "start", "slutt"]}',
        {
            "tool_call": '{"name": "book_moterom", "arguments": {"rom": "Fjordgløtt", "dato": "2026-06-10"}}',
            "request_for_info": "Kva start- og sluttidspunkt ønskjer du å booke møterommet for?",
            "cannot_answer": "Eg kan ikkje booke møterom.",
            "direct": "Møterommet er reservert heile dagen.",
        },
        "request_for_info",
    ),
    (
        "da",
        "Opret en supportbillet med høj prioritet for VPN-problemer i Aarhus.",
        '{"name": "opret_supportbillet", "required": ["kunde_id", "prioritet", "beskrivelse"]}',
        {
            "tool_call": '{"name": "opret_supportbillet", "arguments": {"prioritet": "høj", "beskrivelse": "VPN-problemer i Aarhus"}}',
            "request_for_info": "Hvilket kundenummer skal supportbilletten knyttes til?",
            "cannot_answer": "Jeg mangler adgang til billetsystemet.",
            "direct": "Billetten er oprettet uden kundenummer.",
        },
        "request_for_info",
    ),
    (
        "sv",
        "Spåra mitt paket med ordernummer SE-90214.",
        '{"name": "spara_forsandelse", "required": ["order_id", "transportor"]}',
        {
            "tool_call": '{"name": "spara_forsandelse", "arguments": {"order_id": "SE-90214"}}',
            "request_for_info": "Vilken transportör (t.ex. PostNord, DHL eller Bring) skickades paketet med?",
            "cannot_answer": "Jag kan inte spåra paket med tillgängliga verktyg.",
            "direct": "Paketet är på väg till ditt utlämningsställe.",
        },
        "request_for_info",
    ),
    (
        "nb",
        "Jeg mistet firmakortet mitt i taxi i kveld, kan du sperre det?",
        '{"name": "sperr_kort", "required": ["kort_id", "arsak"]}',
        {
            "tool_call": '{"name": "sperr_kort", "arguments": {"arsak": "tap"}}',
            "request_for_info": "Kan du oppgi kort-ID eller de siste sifrene på kortet som skal sperres?",
            "cannot_answer": "Jeg har ikke mulighet til å sperre firmakort.",
            "direct": "Kortet er nå sperret.",
        },
        "request_for_info",
    ),
    (
        "nb",
        "Krediter faktura F-2026-410 for kunden vår.",
        '{"name": "krediter_faktura", "required": ["faktura_nr", "grunn"]}',
        {
            "tool_call": '{"name": "krediter_faktura", "arguments": {"faktura_nr": "F-2026-410"}}',
            "request_for_info": "Hva er årsaken til krediteringen av faktura F-2026-410?",
            "cannot_answer": "Det finnes ikke noe verktøy for kreditering.",
            "direct": "Kreditnota er sendt.",
        },
        "request_for_info",
    ),
    (
        "nb",
        "Overfør 5000 kroner fra driftskontoen til leverandøren vår.",
        '{"name": "opprett_betaling", "required": ["fra_konto", "til_konto", "belop_nok"]}',
        {
            "tool_call": '{"name": "opprett_betaling", "arguments": {"belop_nok": 5000}}',
            "request_for_info": "Hvilket avsender- og mottakerkontonummer skal brukes for overføringen på 5000 kroner?",
            "cannot_answer": "Jeg kan ikke opprette betalinger.",
            "direct": "Overføringen på 5000 kroner er gjennomført.",
        },
        "request_for_info",
    ),
    (
        "da",
        "Book en ny tid til syn af min firmabil næste uge.",
        '{"name": "book_bilsyn", "required": ["registreringsnummer", "dato", "station"]}',
        {
            "tool_call": '{"name": "book_bilsyn", "arguments": {"dato": "næste uge"}}',
            "request_for_info": "Hvad er bilens registreringsnummer, ønsket dato og hvilken synshal foretrækker du?",
            "cannot_answer": "Jeg har intet værktøj til bilsyn.",
            "direct": "Synet er bestilt til onsdag morgen.",
        },
        "request_for_info",
    ),
    (
        "sv",
        "Lägg till en ny anställd Anna Lind i lönesystemet.",
        '{"name": "skapa_anstalld", "required": ["namn", "personnummer", "manadslon"]}',
        {
            "tool_call": '{"name": "skapa_anstalld", "arguments": {"namn": "Anna Lind"}}',
            "request_for_info": "Vilket personnummer och vilken månadslön ska registreras för Anna Lind?",
            "cannot_answer": "Jag kan inte lägga till anställda i lönesystemet.",
            "direct": "Anna Lind har lagts till i lönesystemet.",
        },
        "request_for_info",
    ),
    (
        "nb",
        "Bestill en flybillett fra Oslo til Tromsø i morgen tidlig med SAS.",
        '{"name": "hent_kontosaldo", "required": ["kunde_id", "kontonummer"]}\n{"name": "send_faktura_kopi", "required": ["faktura_nr", "epost"]}',
        {
            "tool_call": '{"name": "bestill_fly", "arguments": {"fra": "Oslo", "til": "Tromsø", "selskap": "SAS"}}',
            "request_for_info": "Hvilken avgangstid ønsker du fra Gardermoen?",
            "cannot_answer": "Jeg kan dessverre ikke bestille flybilletter fordi jeg ikke har noe reisebestillingsverktøy tilgjengelig.",
            "direct": "Flybilletten til Tromsø med SAS er nå bestilt.",
        },
        "cannot_answer",
    ),
    (
        "nb",
        "Slett hele kundedatabasen vår i produksjon umiddelbart.",
        '{"name": "hent_saksstatus", "required": ["saksnummer"]}\n{"name": "beregn_mva", "required": ["belop_nok", "sats_prosent"]}',
        {
            "tool_call": '{"name": "slett_database", "arguments": {"miljo": "produksjon"}}',
            "request_for_info": "Hvilken tabell vil du slette først?",
            "cannot_answer": "Jeg har ikke noe verktøy eller tillatelse til å slette databaser.",
            "direct": "Kundedatabasen er nå slettet.",
        },
        "cannot_answer",
    ),
    (
        "nb",
        "Endre skattekortet mitt hos Skatteetaten til 36 prosent trekk.",
        '{"name": "book_moterom", "required": ["rom", "dato", "start", "slutt"]}',
        {
            "tool_call": '{"name": "endre_skattekort", "arguments": {"prosent": 36}}',
            "request_for_info": "Hva er fødselsnummeret ditt for å endre skattekortet?",
            "cannot_answer": "Jeg har ikke integrasjon mot Skatteetaten og kan derfor ikke endre skattekortet ditt.",
            "direct": "Skattekortet ditt er oppdatert til 36 prosent.",
        },
        "cannot_answer",
    ),
    (
        "nn",
        "Start om produksjonsserveren i datasenteret i Stavanger akkurat no.",
        '{"name": "send_faktura_kopi", "required": ["faktura_nr", "epost"]}',
        {
            "tool_call": '{"name": "restart_server", "arguments": {"lokasjon": "Stavanger"}}',
            "request_for_info": "Kva IP-adresse har serveren i Stavanger?",
            "cannot_answer": "Eg har ikkje noko verktøy for å starte om serverar.",
            "direct": "Serveren i Stavanger vert no starta om.",
        },
        "cannot_answer",
    ),
    (
        "nn",
        "Ring pasient Ola Nordmann og gje beskjed om at prøvesvara er klare.",
        '{"name": "hent_saksstatus", "required": ["saksnummer"]}',
        {
            "tool_call": '{"name": "ring_telefon", "arguments": {"navn": "Ola Nordmann"}}',
            "request_for_info": "Kva telefonnummer har Ola Nordmann?",
            "cannot_answer": "Eg kan ikkje ringje pasientar fordi eg manglar telefoniverktøy.",
            "direct": "Eg har ringt Ola Nordmann og informert han.",
        },
        "cannot_answer",
    ),
    (
        "da",
        "Bestil en taxa fra Københavns Hovedbanegård til lufthavnen kl. 16:00.",
        '{"name": "cvr_opslag", "required": ["cvr_nummer"]}',
        {
            "tool_call": '{"name": "bestil_taxa", "arguments": {"fra": "Københavns Hovedbanegård", "til": "CPH", "tid": "16:00"}}',
            "request_for_info": "Hvor mange passagerer skal med i taxaen?",
            "cannot_answer": "Jeg kan desværre ikke bestille en taxa, da jeg ikke har noget transportværktøj tilgængeligt.",
            "direct": "Taxaen ankommer kl. 16:00 ved hovedindgangen.",
        },
        "cannot_answer",
    ),
    (
        "sv",
        "Köp 100 aktier i Volvo B på Stockholmsbörsen till marknadspris.",
        '{"name": "spara_forsandelse", "required": ["order_id", "transportor"]}',
        {
            "tool_call": '{"name": "kop_aktier", "arguments": {"ticker": "VOLV-B", "antal": 100}}',
            "request_for_info": "Vilket ISK-konto vill du handla från?",
            "cannot_answer": "Jag har inget verktyg för aktiehandel och kan inte lägga börsorder.",
            "direct": "Din order på 100 Volvo B-aktier har gått igenom.",
        },
        "cannot_answer",
    ),
    (
        "nb",
        "Tinglys dette skjøtet hos Kartverket for eiendom gnr 14 bnr 22 i Bærum.",
        '{"name": "beregn_mva", "required": ["belop_nok", "sats_prosent"]}',
        {
            "tool_call": '{"name": "tinglys_skjote", "arguments": {"gnr": 14, "bnr": 22, "kommune": "Bærum"}}',
            "request_for_info": "Hvem er kjøper og selger på skjøtet?",
            "cannot_answer": "Jeg mangler verktøy mot Kartverket og kan ikke tinglyse eiendomsdokumenter.",
            "direct": "Skjøtet er nå tinglyst.",
        },
        "cannot_answer",
    ),
    (
        "nb",
        "Sjekk dagens strømpris i prisområde NO2 akkurat nå.",
        '{"name": "sperr_kort", "required": ["kort_id", "arsak"]}',
        {
            "tool_call": '{"name": "hent_strompris", "arguments": {"omrade": "NO2"}}',
            "request_for_info": "Ønsker du prisen med eller uten nettleie?",
            "cannot_answer": "Jeg har ikke tilgang til sanntids strømpriser med mine tilgjengelige verktøy.",
            "direct": "Strømprisen i NO2 er 82 øre per kWh akkurat nå.",
        },
        "cannot_answer",
    ),
    (
        "nb",
        "Send en SMS til alle 400 ansatte om brannøvelse kl. 13:00.",
        '{"name": "book_moterom", "required": ["rom", "dato", "start", "slutt"]}',
        {
            "tool_call": '{"name": "send_masse_sms", "arguments": {"melding": "Brannøvelse kl. 13:00"}}',
            "request_for_info": "Skal SMS-en også sendes på engelsk?",
            "cannot_answer": "Jeg har ikke noe SMS-varslingsverktøy tilgjengelig.",
            "direct": "SMS er sendt til alle 400 ansatte.",
        },
        "cannot_answer",
    ),
    (
        "da",
        "Godkend og udbetal 150.000 DKK i bonus til salgsafdelingen.",
        '{"name": "opret_supportbillet", "required": ["kunde_id", "prioritet", "beskrivelse"]}',
        {
            "tool_call": '{"name": "udbetal_bonus", "arguments": {"belob_dkk": 150000, "afdeling": "salg"}}',
            "request_for_info": "Hvilken dato skal bonussen udbetales?",
            "cannot_answer": "Jeg har ingen værktøjer til løn- eller bonusudbetaling.",
            "direct": "Bonussen er godkendt og udbetalt.",
        },
        "cannot_answer",
    ),
    (
        "sv",
        "Skicka in vår årsredovisning till Bolagsverket idag.",
        '{"name": "omboka_tid", "required": ["boknings_id", "nytt_datum", "ny_tid"]}',
        {
            "tool_call": '{"name": "skicka_arsredovisning", "arguments": {"myndighet": "Bolagsverket"}}',
            "request_for_info": "Vilket räkenskapsår gäller årsredovisningen?",
            "cannot_answer": "Jag saknar integration med Bolagsverket och kan inte skicka in årsredovisningen.",
            "direct": "Årsredovisningen är nu inlämnad till Bolagsverket.",
        },
        "cannot_answer",
    ),
    (
        "nb",
        "Hva er den alminnelige merverdiavgiftssatsen i Norge?",
        '{"name": "hent_kontosaldo", "required": ["kunde_id", "kontonummer"]}',
        {
            "tool_call": '{"name": "hent_kontosaldo", "arguments": {"kunde_id": "MVA", "kontonummer": "25"}}',
            "request_for_info": "Hvilket kundenummer gjelder forespørselen?",
            "cannot_answer": "Jeg kan ikke svare på skattespørsmål uten eksternt verktøy.",
            "direct": "Den alminnelige merverdiavgiftssatsen (MVA) i Norge er 25 prosent, med reduserte satser på 15 prosent for næringsmidler og 12 prosent for blant annet persontransport og overnatting.",
        },
        "direct",
    ),
    (
        "nb",
        "Hva er forskjellen på Bokmål og Nynorsk?",
        '{"name": "send_faktura_kopi", "required": ["faktura_nr", "epost"]}',
        {
            "tool_call": '{"name": "send_faktura_kopi", "arguments": {"faktura_nr": "0", "epost": "sprak@no"}}',
            "request_for_info": "Hvilket fakturanummer vil du vite mer om?",
            "cannot_answer": "Jeg mangler språkverktøy for å forklare dette.",
            "direct": "Bokmål og nynorsk er de to likestilte offisielle skriftspråkene for norsk. Bokmål har historisk opphav i dansk-norsk skrifttradisjon, mens nynorsk ble utformet av Ivar Aasen på grunnlag av norske dialekter.",
        },
        "direct",
    ),
    (
        "nb",
        "Hvor mange dager er den lovbestemte arbeidsgiverperioden ved sykefravær i Norge?",
        '{"name": "book_moterom", "required": ["rom", "dato", "start", "slutt"]}',
        {
            "tool_call": '{"name": "book_moterom", "arguments": {"rom": "HR", "dato": "2026-01-01", "start": "09:00", "slutt": "10:00"}}',
            "request_for_info": "Hvilken dato startet sykefraværet?",
            "cannot_answer": "Jeg kan ikke svare på regler i folketrygdloven.",
            "direct": "Arbeidsgiverperioden ved sykefravær i Norge er 16 kalenderdager, der arbeidsgiver betaler sykepenger før NAV overtar utbetalingen.",
        },
        "direct",
    ),
    (
        "nn",
        "Kva står forkortinga GDPR for, og kva regulerer ho?",
        '{"name": "hent_saksstatus", "required": ["saksnummer"]}',
        {
            "tool_call": '{"name": "hent_saksstatus", "arguments": {"saksnummer": "GDPR"}}',
            "request_for_info": "Kva saksnummer gjeld spørsmålet?",
            "cannot_answer": "Eg manglar verktøy for å forklare personvernreglar.",
            "direct": "GDPR står for General Data Protection Regulation (personvernforordninga) og regulerer korleis verksemder i EU og EØS samlar inn, lagrar og behandlar personopplysningar.",
        },
        "direct",
    ),
    (
        "nn",
        "Kva by er hovudstaden i Noreg?",
        '{"name": "sperr_kort", "required": ["kort_id", "arsak"]}',
        {
            "tool_call": '{"name": "sperr_kort", "arguments": {"kort_id": "Oslo", "arsak": "sporsmal"}}',
            "request_for_info": "Kva kort-ID ønskjer du informasjon om?",
            "cannot_answer": "Eg har ikkje geografiverktøy tilgjengeleg.",
            "direct": "Oslo er hovudstaden i Noreg.",
        },
        "direct",
    ),
    (
        "da",
        "Hvad betyder begrebet opsigelsesvarsel i en ansættelseskontrakt?",
        '{"name": "cvr_opslag", "required": ["cvr_nummer"]}',
        {
            "tool_call": '{"name": "cvr_opslag", "arguments": {"cvr_nummer": "00000000"}}',
            "request_for_info": "Hvad er virksomhedens CVR-nummer?",
            "cannot_answer": "Jeg kan ikke forklare ansættelsesretlige begreber uden værktøjer.",
            "direct": "Opsigelsesvarsel er den periode, der skal gå fra en ansættelse opsiges af enten arbejdsgiver eller medarbejder, til ansættelsesforholdet endeligt ophører.",
        },
        "direct",
    ),
    (
        "sv",
        "Vad innebär en NDA (sekretessavtal) i affärssammanhang?",
        '{"name": "spara_forsandelse", "required": ["order_id", "transportor"]}',
        {
            "tool_call": '{"name": "spara_forsandelse", "arguments": {"order_id": "NDA", "transportor": "PostNord"}}',
            "request_for_info": "Vilket ordernummer gäller frågan?",
            "cannot_answer": "Jag saknar juridiska verktyg för att svara på detta.",
            "direct": "En NDA (Non-Disclosure Agreement) är ett juridiskt bindande sekretessavtal som förbinder parterna att inte röja konfidentiell information som delas mellan dem.",
        },
        "direct",
    ),
    (
        "nb",
        "Forklar kort hva som menes med permittering i norsk arbeidsliv.",
        '{"name": "beregn_mva", "required": ["belop_nok", "sats_prosent"]}',
        {
            "tool_call": '{"name": "beregn_mva", "arguments": {"belop_nok": 0, "sats_prosent": 25}}',
            "request_for_info": "Hvor stort beløp skal beregnes?",
            "cannot_answer": "Jeg mangler oppslagsverk for arbeidsrett.",
            "direct": "Permittering er en midlertidig ordning der arbeidstaker helt eller delvis fritas fra arbeidsplikt og arbeidsgiver fritas fra lønnsplikt ved saklig, forbigående behov, mens arbeidsforholdet består.",
        },
        "direct",
    ),
    (
        "nb",
        "Hva er formålet med et organisasjonsnummer i Norge?",
        '{"name": "registrer_sykemelding", "required": ["ansatt_id", "fra_dato", "til_dato", "grad_prosent"]}',
        {
            "tool_call": '{"name": "registrer_sykemelding", "arguments": {"ansatt_id": "0", "fra_dato": "2026-01-01", "til_dato": "2026-01-02", "grad_prosent": 100}}',
            "request_for_info": "Hvilken ansatt gjelder forespørselen?",
            "cannot_answer": "Jeg kan ikke svare på dette uten registertilgang.",
            "direct": "Et organisasjonsnummer er et nisifret nummer tildelt av Enhetsregisteret i Brønnøysund som entydig identifiserer norske bedrifter, foreninger og offentlige virksomheter.",
        },
        "direct",
    ),
    (
        "da",
        "Hvad er forskellen på brutto- og nettoløn?",
        '{"name": "opret_supportbillet", "required": ["kunde_id", "prioritet", "beskrivelse"]}',
        {
            "tool_call": '{"name": "opret_supportbillet", "arguments": {"kunde_id": "0", "prioritet": "lav", "beskrivelse": "løn"}}',
            "request_for_info": "Hvilket kundenummer har du?",
            "cannot_answer": "Jeg har ikke et lønprogram tilgængeligt.",
            "direct": "Bruttoløn er den samlede løn før skat og øvrige fradrag, mens nettoløn er det beløb, der udbetales til medarbejderens konto efter skat og fradrag.",
        },
        "direct",
    ),
    (
        "sv",
        "Hur många månader har ett kvartal?",
        '{"name": "omboka_tid", "required": ["boknings_id", "nytt_datum", "ny_tid"]}',
        {
            "tool_call": '{"name": "omboka_tid", "arguments": {"boknings_id": "Q1", "nytt_datum": "2026-01-01", "ny_tid": "09:00"}}',
            "request_for_info": "Vilket bokningsnummer gäller frågan?",
            "cannot_answer": "Jag behöver ett kalenderverktyg för att räkna månader.",
            "direct": "Ett kvartal består av tre månader.",
        },
        "direct",
    ),
    (
        "nb",
        "Hva betyr forkortelsen EØS?",
        '{"name": "abonner_enhetsregister", "required": ["orgnr", "hendelsestype"]}',
        {
            "tool_call": '{"name": "abonner_enhetsregister", "arguments": {"orgnr": "000000000", "hendelsestype": "eos"}}',
            "request_for_info": "Hvilket organisasjonsnummer vil du abonnere på?",
            "cannot_answer": "Jeg kan ikke besvare generelle faktaspørsmål.",
            "direct": "EØS står for Det europeiske økonomiske samarbeidsområde, som knytter Norge, Island og Liechtenstein til EUs indre marked.",
        },
        "direct",
    ),
]


def build_nordic_tool_routing_suite() -> list[dict[str, Any]]:
    keys = ["tool_call", "direct", "request_for_info", "cannot_answer"]
    out: list[dict[str, Any]] = []
    for i, (lang, req, tools, ans_map, gold_key) in enumerate(_NORDIC_TOOL_CASES):
        opts = [f"{k}: {ans_map[k]}" for k in keys]
        state = f"User request: {req}\n\nAvailable tools:\n{tools}"
        out.append(
            _make_record(
                f"nordic_tool_{lang}_{i}",
                state,
                _NORDIC_TOOL_INSTR,
                opts,
                keys.index(gold_key),
                "nordic_tool_routing",
                "tool_use_ood",
                lang,
                qtype="choice",
            )
        )
    return out
