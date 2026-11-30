#!/usr/bin/env python3
"""Create separate development and locked-test query files from reviewed candidates.

The query text is drafted from source-case facts/issues without model outputs.
The script refuses missing or extra candidates and writes a hash manifest.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "experiments" / "curated_readiness_candidates.jsonl"
OUT = ROOT / "experiments" / "evaluation_pilot"

# doc_id -> (facts, legal issues, research question, issue family)
QUERY_DRAFTS = {
    "1448438": ("A local authority imposed a levy described as a circumstances and property tax on people and businesses in its area.", "Whether the levy is a tax on property, income, or profession, and which legislature may impose it.", "What Supreme Court precedents help classify a local circumstances-and-property levy and assess the legislature's power to impose it?", "tax_and_assessment"),
    "99069": ("Landowners received interest after compulsory acquisition delayed payment of compensation, and the tax authority treated the interest as taxable income.", "How statutory interest connected to land-acquisition compensation should be treated for income-tax purposes.", "What precedents address the tax treatment of interest paid on delayed land-acquisition compensation?", "acquisition_and_compensation"),
    "719435": ("A landlord obtained an eviction decree after a compromise with a tenant; the tenant later objected when the landlord sought to execute it.", "What rent-control requirements apply to a compromise eviction decree, and what objections may be raised at execution?", "What precedents address a tenant's challenge to a compromise eviction decree under rent-control legislation?", "tenancy_and_eviction"),
    "1182204": ("A landlady sought possession of a residential floor for her own occupation, and the tenant disputed her asserted need.", "How a court should assess a landlord's personal-occupation claim under rent-control legislation.", "What precedents guide review of a landlord's claimed need for personal occupation in a rent-controlled residence?", "tenancy_and_eviction"),
    "82038": ("Companies bought residential premises for staff; the occupants and owners disputed whether the staff members were tenants or licensees and whose occupation counted.", "How company-provided employee housing affects tenant status and a corporate owner's own-occupation claim.", "What precedents address a company's claim to recover employee housing where the occupants dispute their status as licensees?", "tenancy_and_eviction"),
    "843083": ("A tenant leased a plot for a fixed term and constructed a cinema building under a lease that addressed possession when the term ended.", "How statutory tenant protections interact with a fixed-term land lease and a covenant concerning a tenant-built structure.", "What precedents address rent-control protection when a fixed-term land lease ends after the tenant has built on the land?", "lease_and_land_use"),
    "760665": ("The government requisitioned a multi-storey building for public use, and the owner disputed the compensation assessed for the premises.", "What factors may be considered when valuing requisitioned property, including comparable rent and property potential.", "What precedents guide compensation valuation for requisitioned buildings and their potential use?", "acquisition_and_compensation"),
    "1726678": ("A municipality assessed property tax on buildings held by joint owners, and the owners challenged the statutory basis and assessment.", "How municipal authority and statutory language govern property-tax assessment.", "What precedents address the authority to levy municipal property tax and interpret the governing statute?", "tax_and_assessment"),
    "23073731": ("A Wakf Board and private parties disputed rights connected with land and possession in Punjab.", "How to assess title, possession, and statutory rights where a Wakf Board asserts an interest in land.", "What Supreme Court precedents may be relevant to a dispute over a Wakf Board's rights in land and possession?", "title_and_possession"),
    "1424394": ("A tenant said the landlord refused rent and sought permission to deposit it in court; the landlord disputed the alleged tender and pursued eviction for default.", "What proof is needed for a tenant's claim that rent was refused, and how that claim affects deposit and eviction proceedings.", "What precedents address rent tender, court deposit, and alleged default when landlord and tenant dispute whether rent was refused?", "tenancy_and_eviction"),
    "1402360": ("Relatives asserted competing rights to a deceased person's property, with one side relying on a claimed family relationship and testamentary document.", "How relationship and testamentary evidence affect competing claims to inherited property.", "What precedents help resolve competing title claims to family property based on alleged marriage, succession, and a will?", "succession_and_partition"),
    "1730322": ("A landowner granted a long-term lease for construction of a building; the parties disputed what should happen to the building when the lease ended.", "How a lease-end covenant interacts with rent-control protections for a lessee who constructed a building.", "What precedents address a tenant-built structure and possession when a long-term land lease expires?", "lease_and_land_use"),
    "908801": ("Creditors sought to execute an earlier decree against agricultural land after later land-reform legislation changed the rights held in the estate.", "How an earlier debt decree may reach land rights created or altered by land-reform legislation.", "What precedents address execution of an older debt decree against agricultural rights created under later land-reform laws?", "land_reform_and_revenue"),
    "782122": ("A claimant sought a share and possession of family property based on legitimacy; another party relied on the statutory presumption concerning birth during marriage.", "What evidence may rebut the legitimacy presumption when inheritance and possession of family property are disputed.", "What precedents address the legitimacy presumption and its effect on a claim to inherit family property?", "succession_and_partition"),
    "1319295": ("A land tribunal recorded an applicant as occupant under Karnataka land-reform legislation, and the parties' successors disputed the resulting land rights.", "How occupancy rights and tribunal orders under land-reform legislation affect competing claims to agricultural land.", "What precedents are relevant when heirs dispute occupancy rights recorded by a land tribunal?", "land_reform_and_revenue"),
    "1355491": ("A landlord brought an eviction suit while a newly completed building was within a statutory exemption period; the decree came after that period.", "How the timing of an eviction suit and decree affects a statutory exemption from rent control.", "What precedents address a rent-control exemption for a new building when suit and decree occur at different times?", "tenancy_and_eviction"),
    "1173284": ("Family members disputed shares in inherited agricultural and residential property and relied on a document recording an earlier arrangement.", "When a partition document requires registration and how unpleaded custom or acquiescence may affect a property claim.", "What precedents address registration and evidentiary use of a family partition document in a property dispute?", "succession_and_partition"),
    "1539874": ("A house was used for both residence and a school, and a new owner sought eviction for personal residence under rent-control legislation.", "How mixed residential and non-residential use affects an eviction claim for the landlord's own residence.", "What precedents address personal-occupation eviction when rented premises have mixed residential and business use?", "tenancy_and_eviction"),
    "87147211": ("A purchaser alleged that land sale documents were executed as security for loans and challenged orders rejecting or requiring changes to the plaint.", "How a court should assess a plaint and proposed amendment in a land-sale dispute involving alleged loan security.", "What precedents address rejection of a plaint and amendment of reliefs in a dispute over land-sale documents said to secure loans?", "title_and_possession"),
    "1186098": ("A company held a mining lease granted before the Forest (Conservation) Act and sought renewal; the State disputed an entitlement to renewal.", "How pre-existing mining leases and statutory forest protections affect renewal of rights to use land.", "What precedents address renewal of a pre-existing mining lease after forest-conservation legislation takes effect?", "lease_and_land_use"),
    "336626": ("A guardian sold a minor's inherited share in land, and after reaching adulthood the former minor transferred an interest to another purchaser; the parties disputed title and possession.", "How a guardian's authority and a minor's later transactions affect competing title claims to inherited land.", "What precedents address a guardian's transfer of a minor's property and a later competing sale of the same land share?", "title_and_possession"),
    "21852": ("A company leased a flat for an employee, who remained in occupation after leaving employment and asserted a personal right to stay.", "What remedies are available when an employee refuses to vacate company-provided housing after employment ends.", "What precedents address recovery of company-leased housing from an employee who remains after resignation?", "tenancy_and_eviction"),
    "622851": ("A bank sought recovery of an agricultural loan through auction of mortgaged farmland; the owner challenged the sale process and purchaser eligibility.", "What notice, procedure, and statutory landholding limits apply to recovery sales of agricultural land.", "What precedents address an owner's challenge to an auction sale of mortgaged agricultural land?", "land_reform_and_revenue"),
    "1716456": ("The State acquired a large tract for residential and commercial development; landowners challenged the compensation amount and comparable sales used in valuation.", "How comparable sales and land potential should be considered in valuing acquired land.", "What precedents guide compensation valuation for land acquired for planned residential or commercial development?", "acquisition_and_compensation"),
    "1016981": ("Several claimants disputed succession to a jagir, including the effect of an adoption and the authority of the revenue body deciding succession.", "How succession rules and the jurisdiction of revenue authorities apply to jagir rights.", "What precedents address succession to jagir or estate rights and the jurisdiction of revenue authorities?", "succession_and_partition"),
    "691833": ("A landlord sought eviction where a tenant had made unauthorized structures, while rent-control legislation changed during the proceedings.", "What relief a court may grant concerning unauthorized structures and pending eviction proceedings after statutory repeal.", "What precedents address eviction relief for unauthorized structures when rent-control legislation changes during a case?", "tenancy_and_eviction"),
    "1622720": ("A will gave a widow a life interest in property and named a daughter as the eventual beneficiary; the widow later made a separate testamentary disposition.", "How the Hindu Succession Act affects a widow's limited interest created by a will and her ability to transfer property.", "What precedents address a widow's testamentary life interest and a later transfer of the same property?", "succession_and_partition"),
    "1797739": ("A landowner sought ejectment of an agricultural tenant, and the parties disputed their rights under the Hyderabad tenancy statute.", "How statutory agricultural tenancy protections apply to an ejectment claim.", "What precedents address a landowner's ejectment claim against an agricultural tenant under tenancy legislation?", "land_reform_and_revenue"),
    "1966631": ("An agricultural estate was sold in execution of a decree while the owner sought relief under debt-relief legislation and challenged the sale.", "How execution-sale procedure interacts with statutory relief available to an agriculturist debtor.", "What precedents address setting aside an execution sale of agricultural property while a debt-relief application is pending?", "land_reform_and_revenue"),
    "948575": ("A landlord sought eviction for personal occupation under rent-control legislation, and the tenant disputed the asserted need and statutory grounds.", "How a court should assess a personal-occupation eviction claim under the applicable rent statute.", "What precedents address a landlord's personal-occupation claim and a tenant's response under rent-control law?", "tenancy_and_eviction"),
    "1864509": ("An ejectment dispute involved a request to review a decision after a party said the court misunderstood counsel's concession.", "When an alleged misunderstanding or error in a property proceeding can support review of a judgment.", "What precedents define review for an apparent error in an ejectment or property judgment?", "procedure_in_property_cases"),
    "128833671": ("A bank auction purchaser, a borrower, and later transferees disputed rights to property after auction and subsequent transactions during litigation.", "How auction completion, subsequent transfers, and court orders affect the parties' rights in secured property.", "What precedents are relevant to a dispute between a bank-auction purchaser, borrower, and later transferees of property?", "title_and_possession"),
    "1518379": ("Land was acquired for industrial development; the owners and State relied on different nearby sale transactions to value the land.", "How comparable sales, distance, and development potential affect compensation for acquired land.", "What precedents guide selection of comparable sales when valuing land acquired for industrial development?", "acquisition_and_compensation"),
    "489786": ("A cinema operator remained in premises after the lease term ended and disputed removal of a cinema licence and the right to challenge it.", "How tenant status after lease expiry affects licensing disputes and who may challenge removal of a licence.", "What precedents address a former tenant's rights concerning a cinema licence after a lease ends?", "lease_and_land_use"),
    "710942": ("A property was sold through an attorney acting under documents executed abroad, and the parties later disputed mortgage redemption and the validity of the sale process.", "What authentication and ratification are required for a power of attorney used to execute property documents abroad.", "What precedents address authentication or later ratification of a power of attorney used in a property sale and mortgage dispute?", "title_and_possession"),
    "792283": ("Competing heirs disputed an estate after one party relied on a registered adoption document and another challenged whether the adoption was valid.", "How the statutory presumption for a registered adoption deed affects succession and a competing inheritance claim.", "What precedents address a registered adoption document and the resulting inheritance rights in an estate?", "succession_and_partition"),
    "1378577": ("Property owners challenged an improvement scheme based on whether the area qualified as a damaged area under the governing statute.", "How statutory definitions and scheme notifications affect the validity of an urban improvement scheme over property.", "What precedents address a challenge to an improvement scheme based on the statutory classification of the affected area?", "land_reform_and_revenue"),
    "1313802": ("Several people claimed interests in a deceased proprietor's estate, and a claimant out of possession sought protection while succession was disputed.", "What interim protection or security may be ordered while competing claims to an estate are litigated.", "What precedents address interim security when a claimant to an estate is out of possession?", "succession_and_partition"),
    "148752910": ("A landowner sought a reference to challenge the compensation award after receiving notice of the award and disputed when the limitation period began.", "How receipt of an award notice affects the time to seek a reference for enhanced land-acquisition compensation.", "What precedents address limitation for seeking a reference against a land-acquisition award?", "acquisition_and_compensation"),
    "107557078": ("A seller and buyer entered a hotel-sale agreement before Partition, exchanged earnest money, and later disputed the contract and payment after the territorial division.", "How Partition and subsequent events affect contractual rights and recovery of earnest money in a property sale.", "What precedents address a property-sale agreement and earnest money affected by Partition and later events?", "title_and_possession"),
    "1424462": ("Members of a family disputed whether assets and income connected with a partnership remained joint-family property or became personal property.", "How a member's act of separation affects the character of joint-family property and related income.", "What precedents address whether family assets or business income remain joint-family property after a member asserts separation?", "succession_and_partition"),
    "639698": ("A tenant consented to an eviction decree and later disputed whether the decree satisfied statutory rent-control requirements or created a new tenancy.", "When a consent eviction decree is valid under accommodation-control legislation and what effect it has on continued possession.", "What precedents address the validity and effect of a consent eviction decree under rent-control law?", "tenancy_and_eviction"),
    "138335": ("An intermediary sought to retain land containing fruit trees, bamboo clumps, and banana plants under an estate-acquisition statute.", "How statutory categories for orchards or agricultural land apply to different types of vegetation on land.", "What precedents address classification of land with fruit trees, bamboo, or banana plants under estate-acquisition law?", "land_reform_and_revenue"),
    "730740": ("A tenant disputed the landlord-tenant relationship while seeking or responding to relief under Delhi rent-control legislation.", "How a tenant's position and the rent controller's jurisdiction interact when the tenancy relationship is disputed.", "What precedents address rent-controller jurisdiction when a party disputes the landlord-tenant relationship?", "tenancy_and_eviction"),
    "659511": ("A purchaser acquired a small parcel after land-acquisition notices had begun and challenged the timing and effect of later acquisition steps.", "How delay between acquisition notices and later declarations affects an acquired-land challenge by a subsequent purchaser.", "What precedents address delay in land-acquisition proceedings and the rights of a subsequent purchaser?", "acquisition_and_compensation"),
    "15115842": ("Family members sought partition and separate possession of joint-family properties; a compromise was recorded with only some parties before additional parties were considered.", "When a compromise in a partition suit binds family members who were not parties to it.", "What precedents address the validity and effect of a compromise in a joint-family property partition suit?", "succession_and_partition"),
    "450236": ("Children of a deceased owner claimed a house and sought relief against a person who had occupied it as a tenant under the former owner.", "How a successor-landlord may establish the tenancy and seek possession or rent from an existing occupant.", "What precedents address a successor owner's rights against a tenant after the original landlord dies?", "tenancy_and_eviction"),
    "149463126": ("Landholders sought an injunction against interference with their land; later objections were raised while a decree was being executed under Delhi land-reform law.", "How execution proceedings and land-reform jurisdiction affect objections to enforcement of a decree concerning land possession.", "What precedents address execution objections and jurisdiction in a dispute over possession of agricultural land?", "land_reform_and_revenue"),
    "1946998": ("Relatives disputed whether a written memorandum listing property allocations recorded an earlier family partition or itself transferred interests requiring registration.", "When a memorandum of family partition requires registration and may be used to prove an earlier partition.", "What precedents address registration and evidentiary use of a family partition memorandum covering land and houses?", "succession_and_partition"),
    "1787598": ("A father had purchased a house in his minor daughter's name; after family relations changed, the parties disputed ownership and possession of the house.", "How the purchase documents and surrounding circumstances affect title to property purchased in a minor child's name.", "What precedents address ownership of a house purchased by a parent in a minor child's name?", "title_and_possession"),
    "217758": ("Villagers challenged a Gram Panchayat's plan to lease common grazing land and argued that the land was reserved for village use during consolidation.", "How village common-land classification and consolidation records affect a Panchayat's power to lease grazing land.", "What precedents address the status and leasing of village common or grazing land?", "land_reform_and_revenue"),
    "95455039": ("Landowners sought enhanced compensation after acquisition and asked a court to excuse delay in pursuing the statutory appeal.", "What principles govern condonation of delay in a land-acquisition compensation appeal.", "What precedents address condonation of delay when a landowner seeks to challenge an acquisition-compensation decision?", "acquisition_and_compensation"),
    "1514910": ("Family shares in evacuee properties were separated and the properties later sold at public auction; relatives disputed the purchaser's rights.", "How allotment and auction under displaced-persons legislation affect competing claims to freehold property.", "What precedents address ownership claims to evacuee property after separation of shares and public auction?", "title_and_possession"),
    "1230877": ("A person with a limited interest in agricultural land leased it, and the parties disputed the tenant's rights under Bombay tenancy legislation.", "How a limited owner's power to lease agricultural land interacts with statutory tenant protections.", "What precedents address a limited owner's lease of agricultural land under tenancy legislation?", "land_reform_and_revenue"),
    "1578644": ("A tenant deposited rent but disputed whether unpaid electricity or amenity charges counted as rent for eviction proceedings.", "How rent-control legislation treats charges for electricity or amenities when assessing default.", "What precedents address whether unpaid utility or amenity charges constitute rent default in an eviction case?", "tenancy_and_eviction"),
    "807232": ("A landlord sought a rented shop to start a business, while the tenant disputed the landlord's personal need and resisted eviction.", "How a court should assess a landlord's stated need for commercial premises under rent-control law.", "What precedents guide a bona fide personal-need claim for a rented shop?", "tenancy_and_eviction"),
    "1151521": ("A party alleged that a decree concerning property had been obtained by concealing a document material to the dispute.", "How fraud or suppression of material documents affects a decree concerning property.", "What precedents address setting aside a property decree alleged to have been obtained by fraud or concealment?", "procedure_in_property_cases"),
    "1757550": ("A buyer and seller agreed to transfer a house and plot, paid earnest money, and disputed the remaining payment and completion of the sale.", "How contractual terms and timing affect a claim for specific performance of a property-sale agreement.", "What precedents address specific performance when parties dispute timing and payment under a house-sale agreement?", "title_and_possession"),
    "1295007": ("A landlord sought eviction for the needs of a foster son, and the tenant disputed whether the foster son counted as a family member under rent-control law.", "How the statutory meaning of a landlord's family affects a personal-use eviction claim.", "What precedents address whether a foster son is a landlord's family member for rent-control eviction purposes?", "tenancy_and_eviction"),
    "190336": ("Land was acquired after an owner had occupied or acquired it, and the parties disputed interest for a period when possession and the acquisition notification did not align.", "When interest is payable for possession taken before or after the land-acquisition notification and award.", "What precedents address interest for possession taken in relation to a land-acquisition notification and award?", "acquisition_and_compensation"),
}

DEV_IDS = {
    "1448438", "719435", "1182204", "82038", "760665", "1726678", "1424394",
    "1730322", "908801", "1319295", "1173284", "1539874", "21852", "622851",
    "1016981", "1622720", "1797739", "1966631", "948575", "1518379",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not CANDIDATES.is_file():
        raise SystemExit(f"Curated candidate file not found: {CANDIDATES}")
    candidates = [json.loads(line) for line in CANDIDATES.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = {str(row["doc_id"]) for row in candidates}
    if len(candidates) != 60 or ids != set(QUERY_DRAFTS):
        missing = sorted(ids - set(QUERY_DRAFTS))
        extra = sorted(set(QUERY_DRAFTS) - ids)
        raise SystemExit(f"Expected exact 60-query map. Missing drafts={missing}; absent candidates={extra}")
    if len(DEV_IDS) != 20 or not DEV_IDS <= ids:
        raise SystemExit("Development split must contain 20 candidate IDs")

    OUT.mkdir(parents=True, exist_ok=True)
    dev_rows, test_rows = [], []
    for candidate in candidates:
        doc_id = str(candidate["doc_id"])
        facts, legal_issues, question, issue_family = QUERY_DRAFTS[doc_id]
        split = "development" if doc_id in DEV_IDS else "test"
        row = {
            "sample_id": candidate["sample_id"],
            "doc_id": doc_id,
            "query_date": candidate["query_date"],
            "source_url": candidate["source_url"],
            "facts": facts,
            "legal_issues": legal_issues,
            "question": question,
            "issue_family": issue_family,
            "split": split,
            "query_status": "needs_human_review",
            "review_status": "author_drafted_source_id_title_date_checked_human_query_review_pending",
        }
        (dev_rows if split == "development" else test_rows).append(row)

    for rows, name in ((dev_rows, "development_queries.jsonl"), (test_rows, "locked_test_queries.jsonl")):
        rows.sort(key=lambda row: row["sample_id"])
        (OUT / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    all_rows = sorted(dev_rows + test_rows, key=lambda row: row["sample_id"])
    (OUT / "all_queries.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_rows), encoding="utf-8")

    manifest = {
        "version": "land-property-pilot-v1",
        "status": "query_content_locked_before_model_outputs_human_review_pending",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_source": str(CANDIDATES.relative_to(ROOT)),
        "candidate_source_sha256": sha256(CANDIDATES),
        "candidate_count": len(candidates),
        "development_count": len(dev_rows),
        "locked_test_count": len(test_rows),
        "development_doc_ids": sorted(DEV_IDS),
        "test_doc_ids": sorted(set(QUERY_DRAFTS) - DEV_IDS),
        "development_query_sha256": sha256(OUT / "development_queries.jsonl"),
        "test_query_sha256": sha256(OUT / "locked_test_queries.jsonl"),
        "all_query_sha256": sha256(OUT / "all_queries.jsonl"),
        "source_review": "Document ID, title, and decision date matched the full-text corpus. Case scope and authored query wording still require human confirmation before model runs.",
        "model_outputs_seen_during_authoring": False,
        "test_set_rule": "Do not tune prompts or models on locked_test_queries.jsonl. Any edit creates a new benchmark version and hash.",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
