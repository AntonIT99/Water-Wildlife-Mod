package com.wolffsmod.waterwildlife.biology;

import org.junit.jupiter.api.Test;

import net.minecraft.util.RandomSource;

import java.lang.reflect.Field;
import java.util.List;
import java.util.Locale;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FishBiologyTest
{
    private static final FishBiology PERCH = Species.EUROPEAN_PERCH;

    @Test
    void perchWeighsWhatFishBaseSays()
    {
        assertEquals(0.203, PERCH.massKilograms(25.0), 0.005);
        assertEquals(1.26, PERCH.massKilograms(45.0), 0.03);
    }

    @Test
    void seabreamWeighsWhatFishBaseSays()
    {
        assertEquals(0.0975, Species.SADDLED_SEABREAM.massKilograms(20.0), 0.002);
        assertEquals(2.0, Species.SADDLED_SEABREAM.health(34.0));
    }

    @Test
    void twoBandedSeabreamWeighsWhatFishBaseSays()
    {
        // The heaviest on record, 1.3 kg, and the longest, 45 cm, come from different sources.
        assertEquals(1.3, Species.TWO_BANDED_SEABREAM.massKilograms(45.0), 0.1);
    }

    @Test
    void pikeWeighsWhatFishBaseSays()
    {
        // The heaviest on record weighed 28.4 kg; the longest was 150 cm.
        assertEquals(1.0, Species.NORTHERN_PIKE.massKilograms(55.0), 0.05);
        assertTrue(Species.NORTHERN_PIKE.massKilograms(150.0) < 28.4);
        assertEquals(7.0, Species.NORTHERN_PIKE.health(110.0));
    }

    /** Half hearts: a small moray hardly hurts, and even the largest shark of its kind does not kill at one blow. */
    @Test
    void bitesFollowTheMass()
    {
        assertEquals(0.7, Species.MEDITERRANEAN_MORAY.bite(80.0), 0.1);
        assertEquals(3.5, Species.GREY_REEF_SHARK.bite(140.0), 0.2);
        assertEquals(9.0, Species.GREY_REEF_SHARK.bite(255.0), 0.3);
        assertTrue(1.5 * Species.GREAT_WHITE_SHARK.bite(602.0) < 20.0);
    }

    /** The width of the disc is their length. */
    @Test
    void stingraysWeighByTheirWidth()
    {
        assertEquals(3.0, Species.COMMON_STINGRAY.massKilograms(45.0), 0.1);
        assertEquals(10.0, Species.OCELLATE_RIVER_STINGRAY.massKilograms(50.0), 0.2);
    }

    /** Curves of Kohler et al. (1996) and others at lengths that many sharks reach. */
    @Test
    void largeSharksWeighWhatTheirCurvesSay()
    {
        assertEquals(642.0, Species.GREAT_WHITE_SHARK.massKilograms(400.0), 15.0);
        assertEquals(164.0, Species.TIGER_SHARK.massKilograms(300.0), 5.0);
        assertEquals(129.0, Species.GREAT_HAMMERHEAD.massKilograms(300.0), 4.0);
        assertEquals(122.0, Species.BULL_SHARK.massKilograms(250.0), 4.0);
        assertEquals(59.0, Species.BLUE_SHARK.massKilograms(250.0), 2.0);
        assertEquals(176.0, Species.SHORTFIN_MAKO.massKilograms(270.0), 4.0);
        assertEquals(121.0, Species.NURSE_SHARK.massKilograms(265.0), 4.0);
        assertEquals(11.9, Species.BLACKTIP_REEF_SHARK.massKilograms(130.0), 0.4);
    }

    @Test
    void roachWeighsWhatFishBaseSays()
    {
        // 50.2 cm and 1.8 kg are the largest on record.
        assertEquals(1.75, Species.COMMON_ROACH.massKilograms(50.2), 0.1);
    }

    @Test
    void mediterraneanFishWeighWhatFishBaseSays()
    {
        assertEquals(0.024, Species.MEDITERRANEAN_DAMSELFISH.massKilograms(13.0), 0.001);
        assertEquals(0.059, Species.MEDITERRANEAN_RAINBOW_WRASSE.massKilograms(18.0), 0.001);
        assertEquals(0.368, Species.SALEMA.massKilograms(30.0), 0.005);
        // The heaviest grouper on record weighed 60 kg; the longest was 150 cm.
        assertTrue(Species.DUSKY_GROUPER.massKilograms(150.0) > 45.0 && Species.DUSKY_GROUPER.massKilograms(150.0) < 60.0);
        assertEquals(11.0, Species.DUSKY_GROUPER.health(120.0), 1.0);
        assertEquals(0.364, Species.RED_SCORPIONFISH.massKilograms(30.0), 0.005);
        // The ends of the range that was measured off Algeria.
        assertEquals(0.025, Species.YELLOWMOUTH_BARRACUDA.massKilograms(18.4), 0.001);
        assertEquals(7.1, Species.YELLOWMOUTH_BARRACUDA.massKilograms(121.0), 0.1);
        assertEquals(1.91, Species.MEDITERRANEAN_MORAY.massKilograms(100.0), 0.02);
        assertEquals(0.0386, Species.ORNATE_WRASSE.massKilograms(15.0), 0.0005);
        assertEquals(0.088, Species.PAINTED_COMBER.massKilograms(20.0), 0.001);
        assertEquals(0.203, Species.STRIPED_RED_MULLET.massKilograms(25.0), 0.002);
        assertEquals(0.0495, Species.SWALLOWTAIL_SEAPERCH.massKilograms(15.0), 0.0005);
    }

    @Test
    void theHornedBarbelWeighsWhatOneInAStudyDid()
    {
        assertEquals(0.00484, Species.HORNED_GOLDEN_LINE_BARBEL.massKilograms(8.6), 0.0002);
    }

    /** Weights are published against the mantle, a fifth of what our lengths count. */
    @Test
    void octopusWeighsWhatItsMantleSays()
    {
        for (double mantle : new double[]{6.0, 12.0, 20.0})
            assertEquals(0.51 * Math.pow(mantle, 2.87) / 1000.0, Species.COMMON_OCTOPUS.massKilograms(5.0 * mantle), 0.01);
        // The heaviest on record has 10 kg.
        assertTrue(Species.COMMON_OCTOPUS.massKilograms(130.0) < 10.0);
        assertEquals(8, Species.COMMON_OCTOPUS.fillets(130.0));
    }

    /** Measured by its mantle, it is a larger bite than that length says. */
    @Test
    void cuttlefishAndSeahorseWeighWhatIsPublished()
    {
        assertEquals(0.89, Species.COMMON_CUTTLEFISH.massKilograms(20.0), 0.02);
        // The heaviest on record, though the relationship gives the longest nearly 11 kg.
        assertEquals(4.0, Species.COMMON_CUTTLEFISH.massKilograms(49.0));
        assertTrue(Species.COMMON_CUTTLEFISH.lengthAsPrey(20.0) > 40.0 && Species.COMMON_CUTTLEFISH.isGiant(45.0));
        assertEquals(0.0046, Species.LONG_SNOUTED_SEAHORSE.massKilograms(12.0), 0.0002);
        assertTrue(Species.LONG_SNOUTED_SEAHORSE.isSpared() && !Species.COMMON_CUTTLEFISH.isSpared());
    }

    @Test
    void jellyfishAreLargeButLight()
    {
        // The heaviest barrel jellyfish on record had 35 kg, and the widest measured 90 cm. For a box jellyfish 6 kg is the most reported.
        assertEquals(35.0, Species.BARREL_JELLYFISH.massKilograms(90.0), 0.1);
        assertTrue(Species.AUSTRALIAN_BOX_JELLYFISH.massKilograms(35.0) < 6.0);
        assertTrue(Species.LIONS_MANE_JELLYFISH.isGiant(200.0) && Species.LIONS_MANE_JELLYFISH.body().isJelly());
        assertFalse(Species.COMMON_OCTOPUS.body().isJelly());
    }

    @Test
    void jellyfishStingAsBadlyAsTheyReallyDo()
    {
        for (FishBiology harmless : List.of(Species.MOON_JELLYFISH, Species.FRIED_EGG_JELLYFISH))
            assertFalse(harmless.tentacles().sting().isFelt());
        assertEquals(Sting.MILD, Species.BARREL_JELLYFISH.tentacles().sting());
        assertEquals(Sting.PAINFUL, Species.MAUVE_STINGER.tentacles().sting());
        assertEquals(Sting.PAINFUL, Species.COMPASS_JELLYFISH.tentacles().sting());
        assertEquals(Sting.SEVERE, Species.LIONS_MANE_JELLYFISH.tentacles().sting());
        assertEquals(Sting.SEVERE, Species.PORTUGUESE_MAN_O_WAR.tentacles().sting());
        assertEquals(Sting.DEADLY, Species.AUSTRALIAN_BOX_JELLYFISH.tentacles().sting());
    }

    @Test
    void southAmericanFishWeighWhatFishBaseSays()
    {
        assertEquals(0.00033, Species.NEON_TETRA.massKilograms(3.0), 0.00001);
        assertEquals(0.031, Species.FRESHWATER_ANGELFISH.massKilograms(10.0), 0.001);
        assertEquals(0.276, Species.RED_BELLIED_PIRANHA.massKilograms(20.0), 0.003);
        // The heaviest on record weighed 40, 44.2 and 200 kg. The longest lengths come from other fish.
        assertTrue(Species.TAMBAQUI.massKilograms(108.0) < 40.0);
        assertTrue(Species.REDTAIL_CATFISH.massKilograms(135.0) < 44.2);
        assertTrue(Species.ARAPAIMA.massKilograms(250.0) > 100.0 && Species.ARAPAIMA.massKilograms(250.0) < 200.0);
    }

    @Test
    void africanFishWeighWhatFishBaseSays()
    {
        assertEquals(0.465, Species.NILE_TILAPIA.massKilograms(30.0), 0.005);
        assertEquals(1.47, Species.AFRICAN_TIGERFISH.massKilograms(50.0), 0.02);
        assertEquals(9.77, Species.NILE_PERCH.massKilograms(100.0), 0.01);
        assertEquals(0.0095, Species.AFRICAN_JEWELFISH.massKilograms(8.0), 0.0002);
        assertEquals(0.066, Species.ELEPHANTNOSE_FISH.massKilograms(20.0), 0.001);
        // The heaviest on record weighed 4.3, 28, 200 and 60 kg.
        assertTrue(Species.NILE_TILAPIA.massKilograms(60.0) < 4.3);
        assertTrue(Species.AFRICAN_TIGERFISH.massKilograms(105.0) < 28.0);
        assertTrue(Species.NILE_PERCH.massKilograms(200.0) < 200.0);
        assertTrue(Species.AFRICAN_SHARPTOOTH_CATFISH.massKilograms(170.0) < 60.0);
    }

    /** Else the tilapia, on which the large hunters live, would be safe from them. */
    @Test
    void africanHuntersFindPrey()
    {
        assertTrue(Species.NILE_PERCH.hunting().suits(Species.NILE_PERCH.typicalLength(), Species.NILE_TILAPIA.typicalLength()));
        assertTrue(Species.AFRICAN_TIGERFISH.hunting().suits(Species.AFRICAN_TIGERFISH.typicalLength(), Species.AFRICAN_JEWELFISH.typicalLength()));
    }

    @Test
    void australianFishWeighWhatIsPublished()
    {
        assertEquals(10.9, Species.MURRAY_COD.massKilograms(100.0), 0.2);
        assertEquals(1.28, Species.GOLDEN_PERCH.massKilograms(45.0), 0.02);
        assertEquals(0.0062, Species.MURRAY_RIVER_RAINBOWFISH.massKilograms(8.0), 0.0002);
        assertEquals(0.78, Species.EEL_TAILED_CATFISH.massKilograms(45.0), 0.03);
        assertEquals(9.77, Species.BARRAMUNDI.massKilograms(100.0), 0.01);
        // The heaviest on record weighed 113.5, 24, 43, 6.8 and 60 kg. Our giants grow about as long.
        assertTrue(Species.MURRAY_COD.massKilograms(180.0) < 113.5);
        assertTrue(Species.GOLDEN_PERCH.massKilograms(76.0) < 24.0);
        assertTrue(Species.AUSTRALIAN_LUNGFISH.massKilograms(170.0) < 43.0);
        assertEquals(6.8, Species.EEL_TAILED_CATFISH.massKilograms(90.0), 0.3);
        assertTrue(Species.BARRAMUNDI.massKilograms(180.0) < 60.0);
    }

    /** The rainbowfish is the only shoal of their waters. */
    @Test
    void australianHuntersFindPrey()
    {
        assertTrue(Species.MURRAY_COD.hunting().suits(Species.MURRAY_COD.typicalLength(), Species.MURRAY_RIVER_RAINBOWFISH.typicalLength()));
        assertTrue(Species.BARRAMUNDI.hunting().suits(Species.BARRAMUNDI.typicalLength(), Species.MURRAY_RIVER_RAINBOWFISH.typicalLength()));
    }

    /** Else a shoal of piranhas would empty a stream of its tetras within minutes. */
    @Test
    void tetrasAreTooSmallForMostHunters()
    {
        assertFalse(Species.RED_BELLIED_PIRANHA.hunting().suits(22.0, Species.NEON_TETRA.maxLength()));
        assertFalse(Species.REDTAIL_CATFISH.hunting().suits(60.0, Species.NEON_TETRA.maxLength()));
        assertTrue(Species.ARAPAIMA.hunting().suits(160.0, Species.RED_BELLIED_PIRANHA.typicalLength()));
    }

    @Test
    void reefFishWeighWhatFishBaseSays()
    {
        assertEquals(0.0074, Species.OCELLARIS_CLOWNFISH.massKilograms(8.0), 0.0001);
        assertEquals(0.167, Species.REGAL_BLUE_TANG.massKilograms(20.0), 0.002);
        assertEquals(0.193, Species.MOORISH_IDOL.massKilograms(21.0), 0.002);
        assertEquals(0.716, Species.EMPEROR_ANGELFISH.massKilograms(40.0), 0.01);
        // The heaviest on record weighed 2.7 kg, at a length above our longest.
        assertTrue(Species.BULLETHEAD_PARROTFISH.massKilograms(48.6) < 2.7);
        // 1.4 kg and 45.7 cm are the largest on record.
        assertTrue(Species.RED_LIONFISH.massKilograms(45.7) > 0.9 && Species.RED_LIONFISH.massKilograms(45.7) < 1.4);
    }

    @Test
    void redSeaFishWeighWhatFishBaseSays()
    {
        assertEquals(0.0224, Species.RED_SEA_CLOWNFISH.massKilograms(10.0), 0.00022);
        assertEquals(0.0773, Species.BLUECHEEK_BUTTERFLYFISH.massKilograms(15.0), 0.00077);
        assertEquals(1.2651, Species.SOHAL_SURGEONFISH.massKilograms(40.0), 0.01265);
        assertEquals(0.5352, Species.RED_SEA_PICASSO_TRIGGERFISH.massKilograms(30.0), 0.00535);
        assertEquals(0.0929, Species.KLUNZINGERS_WRASSE.massKilograms(20.0), 0.00093);
        assertEquals(0.8123, Species.INDIAN_OCEAN_CROCODILEFISH.massKilograms(50.0), 0.00812);
    }

    @Test
    void atlanticFishWeighWhatFishBaseSays()
    {
        assertEquals(0.217, Species.ATLANTIC_MACKEREL.massKilograms(30.0), 0.005);
        assertEquals(0.208, Species.ATLANTIC_HERRING.massKilograms(30.0), 0.005);
        assertEquals(0.376, Species.HADDOCK.massKilograms(35.0), 0.01);
        assertEquals(0.319, Species.CUCKOO_WRASSE.massKilograms(30.0), 0.01);
        // The heaviest on record weighed 12 and 18.1 kg; the longest were 103 and 130 cm.
        assertEquals(12.0, Species.EUROPEAN_SEABASS.massKilograms(103.0), 1.5);
        assertTrue(Species.POLLACK.massKilograms(130.0) > 18.1 && Species.POLLACK.massKilograms(110.0) < 18.1);
    }

    @Test
    void fishOfTheAmericanAtlanticCoastWeighWhatIsPublished()
    {
        assertEquals(0.4454, Species.ATLANTIC_MENHADEN.massKilograms(30.0), 0.0045);
        // The record of the IGFA: 37.14 kg at 137 cm. A fish that heavy is a stout one.
        assertEquals(37.14, Species.STRIPED_BASS.massKilograms(137.0), 7.5);
        assertEquals(2.048, Species.BLUEFISH.massKilograms(60.0), 0.02);
        // The heaviest on record, 4.3 and 11.3 kg, were nearly as long as the longest, 66 and 91 cm.
        assertEquals(4.3, Species.BLACK_SEA_BASS.massKilograms(66.0), 0.6);
        assertEquals(11.3, Species.TAUTOG.massKilograms(91.0), 1.0);
        // The heaviest one on record weighed 684 kg.
        assertTrue(Species.ATLANTIC_BLUEFIN_TUNA.massKilograms(330.0) < 684.0);
    }

    @Test
    void deepSeaFishWeighWhatFishBaseSays()
    {
        assertEquals(0.00495, Species.SPOTTED_LANTERNFISH.massKilograms(8.0), 0.00005);
        assertEquals(0.0269, Species.SLOANES_VIPERFISH.massKilograms(25.0), 0.0003);
        assertEquals(0.0204, Species.HUMPBACK_ANGLERFISH.massKilograms(10.0), 0.0002);
        assertEquals(0.216, Species.GULPER_EEL.massKilograms(55.0), 0.002);
        assertEquals(0.1465, Species.TRIPODFISH.massKilograms(30.0), 0.0015);
        assertEquals(1.073, Species.ABYSSAL_GRENADIER.massKilograms(60.0), 0.011);
    }

    /** Length tells the sexes apart, so nothing may lie between a dwarf male and the smallest female. */
    @Test
    void halfOfTheAnglerfishAreDwarfMales()
    {
        FishBiology fish = Species.HUMPBACK_ANGLERFISH;
        RandomSource random = RandomSource.create(1L);
        int males = 0;
        for (int i = 0; i < 1000; i++)
        {
            double length = fish.randomLength(random);
            assertTrue(length >= fish.minLength() && length <= fish.maxLength());
            males += fish.isMale(length) ? 1 : 0;
        }
        assertTrue(fish.hasDwarfMales() && !Species.LUMPFISH.hasDwarfMales());
        assertEquals(500, males, 60);
    }

    @Test
    void indianOceanFishWeighWhatFishBaseSays()
    {
        assertEquals(0.017, Species.SEA_GOLDIE.massKilograms(10.0), 0.001);
        assertEquals(0.136, Species.POWDER_BLUE_TANG.massKilograms(20.0), 0.005);
        assertEquals(0.215, Species.COMMON_BLUESTRIPE_SNAPPER.massKilograms(25.0), 0.005);
        assertEquals(1.229, Species.ORIENTAL_SWEETLIPS.massKilograms(45.0), 0.03);
        assertEquals(0.355, Species.CORAL_HIND.massKilograms(30.0), 0.01);
        assertEquals(0.411, Species.DASH_AND_DOT_GOATFISH.massKilograms(30.0), 0.01);
    }

    @Test
    void pacificFishWeighWhatIsPublished()
    {
        assertEquals(0.302, Species.GARIBALDI.massKilograms(25.0), 0.01);
        assertEquals(1.344, Species.CALIFORNIA_SHEEPHEAD.massKilograms(45.0), 0.03);
        assertEquals(0.892, Species.COPPER_ROCKFISH.massKilograms(40.0), 0.02);
        // The stock assessment of 2021: females of 100 cm weigh 10 kg.
        assertEquals(10.0, Species.LINGCOD.massKilograms(100.0), 0.1);
        assertEquals(28.2, Species.YELLOWFIN_TUNA.massKilograms(120.0), 0.5);
        // The heaviest on record weighed 200 kg; ours end below the giants.
        assertTrue(Species.YELLOWFIN_TUNA.massKilograms(190.0) < 200.0);
    }

    @Test
    void asianFishWeighWhatFishBaseSays()
    {
        assertEquals(0.030, Species.AYU.massKilograms(18.0), 0.002);
        assertEquals(0.020, Species.POND_LOACH.massKilograms(15.0), 0.001);
        assertEquals(1.52, Species.AMUR_CARP.massKilograms(50.0), 0.05);
        assertEquals(0.904, Species.CHINESE_PERCH.massKilograms(40.0), 0.01);
        assertEquals(0.00044, Species.ZEBRAFISH.massKilograms(3.5), 0.00005);
        // The heaviest mahseer on record weighed 54 kg, and the common length FishBase gives is 183 cm.
        assertEquals(54.0, Species.GOLDEN_MAHSEER.massKilograms(180.0), 1.0);
    }

    @Test
    void aquariumFishWeighWhatFishBaseSays()
    {
        assertEquals(0.00033, Species.GUPPY.massKilograms(2.8), 0.00002);
        assertEquals(0.0056, Species.BRONZE_CORYDORAS.massKilograms(6.0), 0.0002);
        assertEquals(0.0502, Species.BLUE_DISCUS.massKilograms(12.0), 0.002);
        assertEquals(0.0012, Species.SIAMESE_FIGHTING_FISH.massKilograms(5.0), 0.0001);
        assertEquals(0.0018, Species.TIGER_BARB.massKilograms(5.0), 0.0001);
        assertEquals(0.0013, Species.HARLEQUIN_RASBORA.massKilograms(4.0), 0.0001);
        assertEquals(0.0121, Species.DWARF_GOURAMI.massKilograms(9.5), 0.0005);
        assertEquals(0.1036, Species.GOLDFISH.massKilograms(20.0), 0.002);
        // The longest clown loach that FishBase lists has 30.5 cm, and the heaviest 469 g: that one was a stout fish.
        assertEquals(0.27, Species.CLOWN_LOACH.massKilograms(30.5), 0.02);
    }

    @Test
    void smallGuppiesAndLargeBettasAreMales()
    {
        assertTrue(Species.GUPPY.isMale(2.8) && !Species.GUPPY.isMale(4.5));
        assertTrue(Species.SIAMESE_FIGHTING_FISH.isMale(6.0) && !Species.SIAMESE_FIGHTING_FISH.isMale(4.0));
        assertTrue(Species.DWARF_GOURAMI.isMale(8.0) && !Species.DWARF_GOURAMI.isMale(5.0));
    }

    @Test
    void fewGoldfishAreGolden()
    {
        RandomSource random = RandomSource.create(4);
        int golden = 0;
        for (int i = 0; i < 10_000; i++)
            golden += Species.GOLDFISH.randomVariant(random) == null ? 0 : 1;
        assertTrue(golden > 60 && golden < 140, "golden: " + golden);
        assertEquals("gold", Species.GOLDFISH.variant("gold").name());
        assertTrue(Species.GOLDFISH.variant("") == null && PERCH.randomVariant(random) == null);
    }

    /** The field guide draws these two beside each other. */
    @Test
    void theExamplesOfBothSexesDiffer() throws IllegalAccessException
    {
        for (Field field : Species.class.getFields())
        {
            if (field.getType() == FishBiology.class && field.get(null) instanceof FishBiology biology && biology.hasMaleColours())
                assertTrue(biology.isMale(biology.maleExample()) && !biology.isMale(biology.femaleExample()), biology.scientificName());
        }
    }

    @Test
    void europeanFreshwaterFishWeighWhatFishBaseSays()
    {
        assertEquals(0.150, Species.BROWN_TROUT.massKilograms(25.0), 0.005);
        // The heaviest on record weighed 220 g, 7.5 kg, 6 kg, 20 kg and 130 kg. Most of the longest came from other fish.
        assertTrue(Species.GUDGEON.massKilograms(21.0) < 0.22);
        assertEquals(7.5, Species.TENCH.massKilograms(84.0), 0.5);
        assertTrue(Species.COMMON_BREAM.massKilograms(75.0) < 6.0);
        assertTrue(Species.ZANDER.massKilograms(110.0) < 20.0);
        assertEquals(130.0, Species.WELS_CATFISH.massKilograms(273.0), 15.0);
        // The heaviest on record weighed 6.6 kg, 8 kg, 1 kg, 400 g and 5 kg.
        assertTrue(Species.BROOK_TROUT.massKilograms(60.0) < 6.6);
        assertTrue(Species.EUROPEAN_CHUB.massKilograms(65.0) < 8.0);
        assertTrue(Species.COMMON_DACE.massKilograms(40.0) < 1.0);
        assertTrue(Species.RUFFE.massKilograms(29.0) < 0.4);
        assertTrue(Species.LAKE_CHAR.massKilograms(70.0) < 5.0);
    }

    /** The heaviest barbel on record weighed 12 kg, the heaviest crucian carp 3 and the heaviest burbot 34. */
    @Test
    void pondAndRiverFishOfEuropeWeighWhatIsPublished()
    {
        assertEquals(12.0, Species.COMMON_BARBEL.massKilograms(120.0), 2.0);
        assertTrue(Species.CRUCIAN_CARP.massKilograms(55.0) < 3.0);
        assertTrue(Species.BURBOT.massKilograms(152.0) < 34.0);
        for (FishBiology fish : List.of(Species.EUROPEAN_BITTERLING, Species.EURASIAN_MINNOW))
            assertTrue(fish.isMale(fish.maleExample()) && !fish.isMale(fish.femaleExample()), fish.scientificName());
    }

    @Test
    void northSeaFishWeighWhatIsPublished()
    {
        assertEquals(0.64, Species.EUROPEAN_PLAICE.massKilograms(40.0), 0.02);
        // The heaviest on record weighed 3.7, 23.6 and 1.4 kg; the longest were 100, 150 and 104 cm.
        assertEquals(3.7, Species.SMALL_SPOTTED_CATSHARK.massKilograms(100.0), 0.3);
        assertTrue(Species.ATLANTIC_WOLFFISH.massKilograms(125.0) < 23.6 && Species.ATLANTIC_WOLFFISH.massKilograms(150.0) > 23.6);
        assertEquals(1.4, Species.GARFISH.massKilograms(100.0), 0.2);
        // Females of 50 cm weigh about 5 kg.
        assertEquals(5.0, Species.LUMPFISH.massKilograms(50.0), 1.1);
        assertEquals(0.0068, Species.LESSER_SAND_EEL.massKilograms(14.0), 0.0005);
    }

    @Test
    void polarFishWeighWhatIsPublished()
    {
        assertEquals(0.0217, Species.ANTARCTIC_SILVERFISH.massKilograms(15.0), 0.0002);
        assertEquals(23.5, Species.ANTARCTIC_TOOTHFISH.massKilograms(127.0), 0.3);
        assertEquals(0.760, Species.BLACKFIN_ICEFISH.massKilograms(50.0), 0.01);
        assertEquals(0.182, Species.EMERALD_ROCKCOD.massKilograms(25.0), 0.002);
        assertEquals(0.120, Species.POLAR_COD.massKilograms(25.0), 0.002);
        assertEquals(0.194, Species.SHORTHORN_SCULPIN.massKilograms(24.0), 0.002);
        // The heaviest on record weighed 96 kg, and the longest was 200 cm.
        assertEquals(9.77, Species.ATLANTIC_COD.massKilograms(100.0), 0.1);
        assertTrue(Species.ATLANTIC_COD.massKilograms(200.0) < 96.0);
        // Watanabe et al. weighed six of 204 to 343 kg.
        assertEquals(247.0, Species.GREENLAND_SHARK.massKilograms(300.0), 2.0);
    }

    @Test
    void fishOfJapanAndAustraliaWeighWhatIsPublished()
    {
        assertEquals(0.152, Species.JAPANESE_HORSE_MACKEREL.massKilograms(25.0), 0.002);
        assertEquals(0.0838, Species.PACIFIC_SARDINE.massKilograms(20.0), 0.001);
        assertEquals(5.44, Species.JAPANESE_AMBERJACK.massKilograms(80.0), 0.06);
        assertEquals(2.98, Species.TIGER_PUFFERFISH.massKilograms(63.0), 0.03);
        assertEquals(0.0269, Species.OLD_WIFE.massKilograms(17.0), 0.0003);
        assertEquals(8.86, Species.PORT_JACKSON_SHARK.massKilograms(105.0), 0.09);
        assertEquals(1.03, Species.AUSTRALIAN_SALMON.massKilograms(47.0), 0.02);
        // The heaviest on record weighed 14.7 kg; the relationship comes from a relative.
        assertEquals(14.7, Species.ASIAN_SHEEPSHEAD_WRASSE.massKilograms(100.0), 1.5);
    }

    @Test
    void largeWrassesOfJapanAndAustraliaAreMales()
    {
        for (FishBiology wrasse : List.of(Species.ASIAN_SHEEPSHEAD_WRASSE, Species.EASTERN_BLUE_GROPER))
        {
            assertTrue(wrasse.isMale(60.0) && !wrasse.isMale(45.0) && !wrasse.isMale(25.0), wrasse.scientificName());
            assertTrue(wrasse.isMale(wrasse.maleExample()) && !wrasse.isMale(wrasse.femaleExample()), wrasse.scientificName());
        }
    }

    @Test
    void fishOfColdRiversWeighWhatWasMeasured()
    {
        // Record weights beside record lengths, so only roughly the same fish.
        assertEquals(7.7, Species.SOCKEYE_SALMON.massKilograms(84.0), 0.8);
        assertEquals(14.5, Species.BULL_TROUT.massKilograms(103.0), 2.0);
        assertEquals(45.8, Species.SIBERIAN_TAIMEN.massKilograms(150.0), 8.0);
        // The one of 376 cm was estimated at 1,100 pounds.
        assertEquals(499.0, Species.WHITE_STURGEON.massKilograms(376.0), 40.0);
    }

    @Test
    void malesOfColdRiversAndLakeMalawiHaveColoursOfTheirOwn()
    {
        for (FishBiology fish : List.of(Species.SOCKEYE_SALMON, Species.ARCTIC_GRAYLING, Species.REDSIDE_SHINER, Species.ZEBRA_MBUNA, Species.VENUSTUS_CICHLID))
        {
            assertTrue(fish.isMale(fish.maxLength()) && !fish.isMale(fish.minLength()), fish.scientificName());
            assertTrue(fish.isMale(fish.maleExample()) && !fish.isMale(fish.femaleExample()), fish.scientificName());
        }
    }

    @Test
    void mostNumerousFishWeighWhatIsPublished()
    {
        assertEquals(0.00049, Species.VEILED_ANGLEMOUTH.massKilograms(5.0), 0.00001);
        assertEquals(0.0176, Species.PERUVIAN_ANCHOVETA.massKilograms(14.0), 0.0003);
        assertEquals(0.644, Species.ALASKA_POLLOCK.massKilograms(45.0), 0.01);
        assertEquals(3.63, Species.SKIPJACK_TUNA.massKilograms(60.0), 0.05);
        assertEquals(1.19, Species.FLATHEAD_GREY_MULLET.massKilograms(50.0), 0.02);
        assertEquals(0.70, Species.LARGEHEAD_HAIRTAIL.massKilograms(100.0), 0.01);
        assertEquals(0.00148, Species.THREE_SPINED_STICKLEBACK.massKilograms(5.1), 0.00003);
        assertEquals(0.00065, Species.WESTERN_MOSQUITOFISH.massKilograms(4.0), 0.00001);
        assertEquals(4.69, Species.GRASS_CARP.massKilograms(70.0), 0.06);
        assertEquals(2.9, Species.SILVER_CARP.massKilograms(60.0), 0.04);
        assertEquals(0.0262, Species.COMMON_BLEAK.massKilograms(15.0), 0.0004);
    }

    @Test
    void smallSticklebacksAndMosquitofishAreMales()
    {
        for (FishBiology fish : List.of(Species.THREE_SPINED_STICKLEBACK, Species.WESTERN_MOSQUITOFISH))
        {
            assertTrue(fish.isMale(3.0) && !fish.isMale(6.0), fish.scientificName());
            assertTrue(fish.isMale(fish.maleExample()) && !fish.isMale(fish.femaleExample()), fish.scientificName());
        }
    }

    @Test
    void largeFishOfWarmAndNorthernSeasWeighWhatWasMeasured()
    {
        // Record weights beside record lengths, so only roughly the same fish.
        assertEquals(50.0, Species.GREAT_BARRACUDA.massKilograms(200.0), 5.0);
        assertEquals(161.0, Species.ATLANTIC_TARPON.massKilograms(250.0), 25.0);
        assertEquals(9.6, Species.LEOPARD_GROUPER.massKilograms(86.0), 3.0);
        // The formula makes the longest one lighter than the heaviest known, 363 kg.
        assertEquals(265.0, Species.PACIFIC_HALIBUT.massKilograms(267.0), 15.0);
    }

    @Test
    void largeMexicanHogfishAreMales()
    {
        assertTrue(Species.MEXICAN_HOGFISH.isMale(Species.MEXICAN_HOGFISH.maleExample()) && !Species.MEXICAN_HOGFISH.isMale(Species.MEXICAN_HOGFISH.femaleExample()));
        assertEquals("golden", Species.LEOPARD_GROUPER.variant("golden").name());
    }

    @Test
    void riverFishOfTheSouthernAndWesternAmericasWeighWhatWasMeasured()
    {
        assertEquals(1.042, Species.CREOLE_PERCH.massKilograms(43.2), 0.25);
        assertEquals(3.8, Species.TRAHIRA.massKilograms(65.0), 0.5);
        // Nearly 80 lb at nearly 6 ft.
        assertEquals(36.0, Species.COLORADO_PIKEMINNOW.massKilograms(180.0), 8.0);
        // Slender: as long as a bass, but a few hundred grams.
        assertEquals(0.38, Species.SHORT_FINNED_EEL.massKilograms(65.0), 0.05);
    }

    @Test
    void grownMalesOfThePupfishTheRainbowfishAndTheSuckerWearTheirColours()
    {
        for (FishBiology fish : List.of(Species.DESERT_PUPFISH, Species.EASTERN_RAINBOWFISH, Species.RAZORBACK_SUCKER))
            assertTrue(fish.isMale(fish.maleExample()) && !fish.isMale(fish.femaleExample()), fish.scientificName());
    }

    @Test
    void largeFishOfAfricaAndSouthAsiaStayBelowTheirRecords()
    {
        assertEquals(27.8, Species.GOLIATH_TIGERFISH.massKilograms(133.0), 3.0);
        assertEquals(57.0, Species.GOONCH.massKilograms(200.0), 5.0);
        assertTrue(Species.VUNDU.massKilograms(150.0) < 55.0 && Species.LARGEMOUTH_YELLOWFISH.massKilograms(82.5) < 22.2);
    }

    @Test
    void onlyGrownMalesOfTheRosyBarbAreRed()
    {
        assertTrue(Species.ROSY_BARB.isMale(Species.ROSY_BARB.maleExample()) && !Species.ROSY_BARB.isMale(Species.ROSY_BARB.femaleExample()));
    }

    @Test
    void amongChubbyheadBarbsFemalesGrowLargerAndAmongCongoTetrasMales()
    {
        assertTrue(Species.CHUBBYHEAD_BARB.maleExample() < Species.CHUBBYHEAD_BARB.femaleExample());
        assertTrue(Species.CONGO_TETRA.maleExample() > Species.CONGO_TETRA.femaleExample());
    }

    @Test
    void smallSculpinsAreMales()
    {
        FishBiology sculpin = Species.SHORTHORN_SCULPIN;
        assertTrue(sculpin.isMale(18.0) && !sculpin.isMale(25.0) && !sculpin.isMale(38.0));
        assertTrue(sculpin.isMale(sculpin.maleExample()) && !sculpin.isMale(sculpin.femaleExample()));
    }

    @Test
    void fishOfMediterraneanShallowsWeighWhatIsPublished()
    {
        assertEquals(0.553, Species.GILTHEAD_SEABREAM.massKilograms(35.0), 0.006);
        assertEquals(0.161, Species.EAST_ATLANTIC_PEACOCK_WRASSE.massKilograms(25.0), 0.002);
        assertEquals(0.0135, Species.CARDINALFISH.massKilograms(10.0), 0.0001);
        assertEquals(0.00341, Species.BIG_SCALE_SAND_SMELT.massKilograms(8.0), 3E-05);
        assertEquals(0.00141, Species.BLACK_FACED_BLENNY.massKilograms(6.0), 1E-05);
        assertEquals(0.0419, Species.WIDE_EYED_FLOUNDER.massKilograms(16.0), 0.0004);
    }

    @Test
    void largeMalesOfMediterraneanShallowsHaveColoursOfTheirOwn()
    {
        for (FishBiology fish : List.of(Species.EAST_ATLANTIC_PEACOCK_WRASSE, Species.BLACK_FACED_BLENNY, Species.WIDE_EYED_FLOUNDER))
            assertTrue(fish.isMale(fish.maleExample()) && !fish.isMale(fish.femaleExample()), fish.scientificName());
    }

    @Test
    void smallLumpfishAreMales()
    {
        FishBiology lumpfish = Species.LUMPFISH;
        assertTrue(lumpfish.isMale(25.0) && !lumpfish.isMale(33.0) && !lumpfish.isMale(45.0));
        assertTrue(lumpfish.isMale(lumpfish.maleExample()) && !lumpfish.isMale(lumpfish.femaleExample()));
        assertTrue(lumpfish.maleExample() < lumpfish.femaleExample());
        FishBiology wrasse = Species.CUCKOO_WRASSE;
        assertTrue(wrasse.isMale(30.0) && !wrasse.isMale(20.0) && wrasse.isMale(wrasse.maleExample()) && !wrasse.isMale(wrasse.femaleExample()));
        assertFalse(PERCH.isMale(12.0) || PERCH.isMale(45.0));
        RandomSource random = RandomSource.create(3);
        int males = 0;
        for (int i = 0; i < 10_000; i++)
            males += lumpfish.isMale(lumpfish.randomLength(random)) ? 1 : 0;
        assertTrue(males > 3_000 && males < 5_500, "males: " + males);
    }

    @Test
    void onlySomeWrassesAreLargeMales()
    {
        RandomSource random = RandomSource.create(2);
        FishBiology wrasse = Species.MEDITERRANEAN_RAINBOW_WRASSE;
        int males = 0;
        for (int i = 0; i < 10_000; i++)
            males += wrasse.randomLength(random) >= wrasse.maleLength() ? 1 : 0;
        assertTrue(males > 500 && males < 2_500, "males: " + males);
    }

    @Test
    void healthGrowsWithTheFishAndIsNeverZero()
    {
        assertEquals(1.0, PERCH.health(12.0));
        assertEquals(1.0, PERCH.health(25.0));
        assertEquals(3.0, PERCH.health(45.0));
    }

    @Test
    void largerFishGiveMoreFillets()
    {
        assertEquals(1, PERCH.fillets(12.0));
        assertEquals(1, PERCH.fillets(22.0));
        assertEquals(4, PERCH.fillets(45.0));
        assertEquals(3, Species.NORTHERN_PIKE.fillets(50.0));
        assertEquals(9, Species.NORTHERN_PIKE.fillets(110.0));
    }

    @Test
    void lengthsCentreOnTheTypicalOneAndUseTheWholeRange()
    {
        RandomSource random = RandomSource.create(1);
        int longer = 0;
        int solitary = 0;
        int nearlyLongest = 0;
        for (int i = 0; i < 10_000; i++)
        {
            double length = PERCH.randomLength(random);
            assertTrue(length >= PERCH.minLength() && length <= PERCH.maxLength());
            longer += length > PERCH.typicalLength() ? 1 : 0;
            solitary += length >= PERCH.solitaryLength() ? 1 : 0;
            nearlyLongest += length > 0.9 * PERCH.usualMaxLength() ? 1 : 0;
        }
        assertEquals(5_000, longer, 200);
        assertTrue(solitary > 200 && solitary < 1_000, "solitary: " + solitary);
        assertTrue(nearlyLongest > 10 && nearlyLongest < 200, "nearly longest: " + nearlyLongest);
    }

    @Test
    void giantsAreRareAndLeaveTheOthersAsTheyWere()
    {
        RandomSource random = RandomSource.create(4);
        int giants = 0;
        int nearlyLongest = 0;
        for (int i = 0; i < 100_000; i++)
        {
            double length = PERCH.randomLength(random);
            assertTrue(length <= PERCH.maxLength());
            giants += PERCH.isGiant(length) ? 1 : 0;
            nearlyLongest += length > 0.9 * PERCH.maxLength() ? 1 : 0;
        }
        assertEquals(500, giants, 100);
        assertTrue(nearlyLongest > 0 && nearlyLongest < giants / 2, "nearly longest: " + nearlyLongest);
        assertEquals(45.0, PERCH.usualLength(60.0));
        // A species without giants has none, and other changes to a species keep its giants.
        assertEquals(Species.OCELLARIS_CLOWNFISH.maxLength(), Species.OCELLARIS_CLOWNFISH.usualMaxLength());
        assertTrue(Species.COMMON_OCTOPUS.isGiant(150.0) && Species.LUMPFISH.isGiant(55.0) && Species.LUMPFISH.withSmallMales().isGiant(55.0));
    }

    @Test
    void northAmericanFishWeighWhatIsPublished()
    {
        // The heaviest on record: 26.3 kg for the catfish and 22.8 kg for the gar, about as long as our giants grow.
        assertEquals(9.6, Species.CHANNEL_CATFISH.massKilograms(100.0), 0.3);
        assertTrue(Species.CHANNEL_CATFISH.massKilograms(132.0) < 26.3);
        assertEquals(11.0, Species.LONGNOSE_GAR.massKilograms(150.0), 0.3);
        assertTrue(Species.LONGNOSE_GAR.massKilograms(183.0) < 22.8);
        // The heaviest pumpkinseed weighed 0.63 to 0.68 kg.
        assertTrue(Species.PUMPKINSEED.massKilograms(25.0) < 0.63);
        assertEquals(0.9, Species.LARGEMOUTH_BASS.massKilograms(40.0), 0.05);
        assertEquals(0.227, Species.RAINBOW_TROUT.massKilograms(28.0), 0.01);
        assertEquals(0.021, Species.GOLDEN_SHINER.massKilograms(12.0), 0.001);
    }

    @Test
    void warmOceanFishWeighWhatFishBaseSays()
    {
        assertEquals(2.8758, Species.HUMPHEAD_WRASSE.massKilograms(60.0), 0.02876);
        assertEquals(14.1233, Species.GIANT_TREVALLY.massKilograms(100.0), 0.14123);
        assertEquals(0.1156, Species.LONGSPINE_PORCUPINEFISH.massKilograms(15.0), 0.00116);
        assertEquals(1.3262, Species.RIBBON_EEL.massKilograms(94.0), 0.01326);
        assertEquals(6.7614, Species.MAHI_MAHI.massKilograms(100.0), 0.06761);
        assertEquals(0.0815, Species.SPOTTED_GARDEN_EEL.massKilograms(40.0), 0.00081);
        // The heaviest on record: 191 kg, 80 kg and 40 kg. The published length of 210 cm would make a mahi-mahi heavier than that.
        assertTrue(Species.HUMPHEAD_WRASSE.massKilograms(229.0) < 191.0 && Species.GIANT_TREVALLY.massKilograms(170.0) < 80.0 && Species.MAHI_MAHI.massKilograms(160.0) < 40.0);
    }

    /** In the ribbon eel the small ones are the males, in the other two the large ones. */
    @Test
    void lengthTellsTheSexesOfWarmOceanFish()
    {
        assertTrue(Species.RIBBON_EEL.isMale(80.0) && !Species.RIBBON_EEL.isMale(110.0));
        assertTrue(!Species.GIANT_TREVALLY.isMale(80.0) && Species.GIANT_TREVALLY.isMale(130.0));
        assertTrue(!Species.MAHI_MAHI.isMale(80.0) && Species.MAHI_MAHI.isMale(130.0));
    }

    /** Lockyer's formulas give what whalers weighed, and the game allows no more health than 1024. */
    @Test
    void fishOfTheCaribbeanReefWeighWhatIsPublished()
    {
        assertEquals(0.6247, Species.FRENCH_ANGELFISH.massKilograms(28.0), 0.00625);
        assertEquals(0.8728, Species.STOPLIGHT_PARROTFISH.massKilograms(38.0), 0.00873);
        assertEquals(0.3530, Species.ATLANTIC_BLUE_TANG.massKilograms(25.0), 0.00353);
        assertEquals(0.8058, Species.YELLOWTAIL_SNAPPER.massKilograms(40.0), 0.00806);
        assertEquals(3.0430, Species.NASSAU_GROUPER.massKilograms(60.0), 0.03043);
        assertEquals(8.0949, Species.GREEN_MORAY.massKilograms(150.0), 0.08095);
        assertTrue(Species.GREEN_MORAY.massKilograms(250.0) < 45.0 && Species.NASSAU_GROUPER.massKilograms(122.0) < 28.0);
    }

    @Test
    void youngLoseTheirColoursAsTheyGrow()
    {
        assertTrue(Species.ATLANTIC_BLUE_TANG.isYoung(5.0));
        assertFalse(Species.ATLANTIC_BLUE_TANG.isYoung(9.0));
        assertFalse(Species.REGAL_BLUE_TANG.isYoung(1.0));
        RandomSource random = RandomSource.create(1);
        for (FishBiology biology : List.of(Species.ATLANTIC_BLUE_TANG, Species.FRENCH_ANGELFISH, Species.MEDITERRANEAN_DAMSELFISH, Species.EMPEROR_ANGELFISH, Species.QUEEN_ANGELFISH,
            Species.ORIENTAL_SWEETLIPS, Species.GARIBALDI, Species.BULLETHEAD_PARROTFISH, Species.RIBBON_EEL, Species.CALIFORNIA_SHEEPHEAD, Species.MEXICAN_HOGFISH, Species.ASIAN_SHEEPSHEAD_WRASSE,
            Species.HUMPHEAD_WRASSE, Species.RED_BELLIED_PIRANHA, Species.NURSE_SHARK, Species.TIGER_SHARK, Species.BARRAMUNDI, Species.CORAL_HIND, Species.GREAT_BARRACUDA, Species.LONGNOSE_GAR,
            Species.BROWN_TROUT, Species.RAINBOW_TROUT, Species.BROOK_TROUT, Species.LUMPFISH))
        {
            int young = 0;
            for (int i = 0; i < 1000; i++)
            {
                young += biology.isBornYoung(random) ? 1 : 0;
                assertTrue(biology.isYoung(Math.round(biology.randomYoungLength(random))));
                assertFalse(biology.isYoung(biology.randomLength(random)));
            }
            assertEquals(1000.0 / biology.young().oneIn(), young, 40.0);
            assertTrue(biology.isYoung(biology.youngExample()) && biology.isYoung(biology.young().shortest()));
            // An animal is never made longer than its young are.
            assertEquals(biology.young().shortest(), biology.clampLength(biology.young().shortest()));
            // Small males too get their colours only after those of the young.
            assertFalse(biology.isMale(biology.youngExample()));
            // Other changes to a species keep its young.
            assertTrue(biology.withGiants(80.0).hasYoungColours());
        }
    }

    @Test
    void aRayIsMeasuredByItsDiscAndCountsAsPreyByItsWeight()
    {
        assertTrue(Species.SOUTHERN_STINGRAY.massKilograms(150.0) < 135.6);
        assertTrue(Species.SOUTHERN_STINGRAY.lengthAsPrey(90.0) > 1.2 * 90.0);
    }

    @Test
    void animalsOfTheKelpForestWeighWhatIsPublished()
    {
        assertEquals(71.0, Species.GIANT_PACIFIC_OCTOPUS.massKilograms(300.0), 1.0);
        // The heaviest one known; the relationship on FishBase would make it seven times as heavy.
        assertEquals(18.4, Species.WOLF_EEL.massKilograms(240.0), 0.4);
        assertEquals(6.81e-6 * Math.pow(40.0, 3.211), Species.KELP_GREENLING.massKilograms(40.0), 0.01);
    }

    @Test
    void theLargestAnimalsWeighWhatIsPublished()
    {
        assertEquals(88700.0, Species.BLUE_WHALE.massKilograms(2400.0), 900.0);
        assertEquals(13600.0, Species.SPERM_WHALE.massKilograms(1100.0), 200.0);
        assertEquals(45000.0, Species.SPERM_WHALE.massKilograms(1600.0), 1200.0);
        assertEquals(8911.0, Species.WHALE_SHARK.massKilograms(1000.0), 90.0);
        for (FishBiology giant : List.of(Species.BLUE_WHALE, Species.SPERM_WHALE, Species.WHALE_SHARK))
        {
            assertTrue(giant.isHuge() && giant.isSpared());
            assertTrue(giant.health(giant.maxLength()) < 1024.0);
        }
        assertFalse(Species.GREENLAND_SHARK.isHuge() || Species.GREENLAND_SHARK.isSpared());
        assertTrue(!Species.SPERM_WHALE.isMale(1100.0) && Species.SPERM_WHALE.isMale(1600.0));
    }

    /** FishBase's curves at the usual length. The longest John Dory and its heaviest, 8 kg, agree. */
    @Test
    void fishOfTheRivieraWeighWhatFishBaseSays()
    {
        assertEquals(0.145, Species.WHITE_SEABREAM.massKilograms(22.0), 0.003);
        assertEquals(0.0805, Species.BOGUE.massKilograms(20.0), 0.001);
        assertEquals(0.241, Species.BROWN_MEAGRE.massKilograms(28.0), 0.003);
        assertEquals(1.52, Species.COMMON_DENTEX.massKilograms(50.0), 0.02);
        assertEquals(8.0, Species.JOHN_DORY.massKilograms(90.0), 0.1);
        assertEquals(0.176, Species.GREATER_WEEVER.massKilograms(30.0), 0.002);
    }

    /** Females grow larger. */
    @Test
    void smallWeeversAreMales()
    {
        assertTrue(Species.GREATER_WEEVER.isMale(18.0));
        assertFalse(Species.GREATER_WEEVER.isMale(30.0));
    }

    /** FishBase's curves at the usual length, and for the dogfish at the one that fits its heaviest. */
    @Test
    void fishOfTheBlackSeaWeighWhatFishBaseSays()
    {
        assertEquals(0.0146, Species.EUROPEAN_ANCHOVY.massKilograms(13.5), 0.0003);
        assertEquals(1.35, Species.ATLANTIC_BONITO.massKilograms(50.0), 0.02);
        assertEquals(1.77, Species.TURBOT.massKilograms(50.0), 0.03);
        assertEquals(0.0422, Species.ROUND_GOBY.massKilograms(15.0), 0.001);
        assertEquals(9.1, Species.SPINY_DOGFISH.massKilograms(131.0), 0.2);
        assertEquals(79.0, Species.BELUGA_STURGEON.massKilograms(215.0), 1.5);
        // Large, but none of the giants, which are spared and need room for their whole body.
        assertFalse(Species.BELUGA_STURGEON.isHuge());
    }

    /** Males of the goby are the larger ones, unlike those of the weever. */
    @Test
    void largeGobiesAreMales()
    {
        assertTrue(Species.ROUND_GOBY.isMale(20.0));
        assertFalse(Species.ROUND_GOBY.isMale(12.0));
    }

    /** FishBase's curves at the usual length. */
    @Test
    void fishOfRiversAndLakesOfTheWorldWeighWhatFishBaseSays()
    {
        assertEquals(0.000505, Species.MARBLED_HATCHETFISH.massKilograms(3.0), 0.0000101);
        assertEquals(0.203, Species.EUROPEAN_EEL.massKilograms(48.0), 0.0041);
        assertEquals(0.212, Species.COMMON_NASE.massKilograms(27.0), 0.0042);
        assertEquals(0.404, Species.SMALLMOUTH_BASS.massKilograms(32.0), 0.0081);
        assertEquals(0.0680, Species.BANDED_ARCHERFISH.massKilograms(16.0), 0.00136);
        assertEquals(0.187, Species.CUTTHROAT_TROUT.massKilograms(27.0), 0.0037);
        assertEquals(0.00845, Species.EUROPEAN_BULLHEAD.massKilograms(9.0), 0.000169);
        assertEquals(1.01, Species.ASP.massKilograms(50.0), 0.020);
        assertEquals(1.36, Species.SILVER_AROWANA.massKilograms(60.0), 0.027);
        assertEquals(0.00996, Species.PEARL_GOURAMI.massKilograms(8.5), 0.000199);
        assertEquals(4.68, Species.HUCHEN.massKilograms(72.0), 0.094);
        assertEquals(0.0955, Species.YELLOW_PERCH.massKilograms(19.0), 0.00191);
        assertEquals(1.33, Species.GIANT_SNAKEHEAD.massKilograms(58.0), 0.027);
        assertEquals(5.12, Species.MUSKELLUNGE.massKilograms(90.0), 0.102);
        assertEquals(0.00389, Species.KRIBENSIS.massKilograms(6.5), 0.000078);
        assertEquals(0.254, Species.EUROPEAN_GRAYLING.massKilograms(30.0), 0.0051);
        assertEquals(11.94, Species.ELECTRIC_EEL.massKilograms(120.0), 0.239);
        assertEquals(0.0662, Species.BLUEGILL.massKilograms(15.0), 0.00132);
        assertEquals(0.358, Species.OSCAR.massKilograms(22.0), 0.0072);
        assertEquals(1.25, Species.WALLEYE.massKilograms(48.0), 0.025);
        assertEquals(0.631, Species.PAYARA.massKilograms(36.0), 0.0126);
        assertEquals(1.24, Species.BOWFIN.massKilograms(56.0), 0.025);
        assertEquals(17.18, Species.AMERICAN_PADDLEFISH.massKilograms(120.0), 0.344);
        assertEquals(64.68, Species.MEKONG_GIANT_CATFISH.massKilograms(160.0), 1.294);
    }

    /** The published curve makes too much of the longest ones, so they stop at the heaviest on record. */
    @Test
    void theLargestOfRiversAndLakesStayWithinTheHeaviestOnRecord()
    {
        assertTrue(Species.MUSKELLUNGE.massKilograms(183.0) < 31.9);
        assertTrue(Species.AMERICAN_PADDLEFISH.massKilograms(221.0) < 90.8);
        assertTrue(Species.ELECTRIC_EEL.massKilograms(250.0) < 20.1);
        assertFalse(Species.MEKONG_GIANT_CATFISH.isHuge());
    }

    @Test
    void smallBowfinsAndLargeCichlidsAreMales()
    {
        assertTrue(Species.BOWFIN.isMale(45.0) && !Species.BOWFIN.isMale(70.0));
        assertTrue(Species.KRIBENSIS.isMale(9.0) && !Species.KRIBENSIS.isMale(6.5));
        assertTrue(Species.EUROPEAN_GRAYLING.isMale(40.0) && !Species.EUROPEAN_GRAYLING.isMale(30.0));
    }

    /** FishBase's curves at the usual length, and for the turtle the weights that Caldwell measured. */
    @Test
    void animalsOfWarmReefsWeighWhatIsPublished()
    {
        assertEquals(1.24, Species.LONGFIN_BATFISH.massKilograms(38.0), 0.025);
        assertEquals(89.05, Species.GREEN_SEA_TURTLE.massKilograms(95.0), 1.781);
        assertEquals(0.0399, Species.COPPERBAND_BUTTERFLYFISH.massKilograms(14.0), 0.00080);
        assertEquals(0.0914, Species.FOXFACE_RABBITFISH.massKilograms(18.0), 0.00183);
        assertEquals(0.438, Species.CLOWN_TRIGGERFISH.massKilograms(28.0), 0.0088);
        assertEquals(0.00441, Species.BANGGAI_CARDINALFISH.massKilograms(6.0), 0.000088);
        assertEquals(0.00200, Species.ROYAL_GRAMMA.massKilograms(5.5), 0.000040);
        assertEquals(0.00145, Species.MANDARINFISH.massKilograms(5.0), 0.000029);
        assertEquals(0.0264, Species.FOUREYE_BUTTERFLYFISH.massKilograms(9.5), 0.00053);
        assertEquals(0.541, Species.QUEEN_TRIGGERFISH.massKilograms(30.0), 0.0108);
        assertEquals(0.00465, Species.BLUE_GREEN_CHROMIS.massKilograms(6.5), 0.000093);
        assertEquals(0.00522, Species.BLUESTREAK_CLEANER_WRASSE.massKilograms(8.5), 0.000104);
        assertEquals(15.74, Species.WHITETIP_REEF_SHARK.massKilograms(135.0), 0.315);
        assertEquals(7.14, Species.GIANT_MORAY.massKilograms(150.0), 0.143);
        assertEquals(0.267, Species.CHINESE_TRUMPETFISH.massKilograms(55.0), 0.0053);
        assertEquals(42.55, Species.WEST_INDIAN_OCEAN_COELACANTH.massKilograms(145.0), 0.851);
        assertEquals(0.0862, Species.LONGFIN_BANNERFISH.massKilograms(15.0), 0.00172);
        assertEquals(0.814, Species.HOGFISH.massKilograms(35.0), 0.0163);
        assertEquals(0.0508, Species.YELLOW_TANG.massKilograms(14.0), 0.00102);
        assertEquals(1013.31, Species.GIANT_MANTA_RAY.massKilograms(430.0), 20.266);
        assertEquals(0.0663, Species.FRENCH_GRUNT.massKilograms(17.0), 0.00133);
        assertEquals(0.270, Species.YELLOW_BOXFISH.massKilograms(22.0), 0.0054);
        assertEquals(0.376, Species.REEF_STONEFISH.massKilograms(27.0), 0.0075);
        assertEquals(29.94, Species.SPOTTED_EAGLE_RAY.massKilograms(135.0), 0.599);
        assertEquals(77.7, Species.GREEN_SEA_TURTLE.massKilograms(90.0), 1.0);
    }

    /** The published curve makes too much of the longest ones, so they stop at the heaviest on record. */
    @Test
    void theLargestOfWarmReefsStayWithinTheHeaviestOnRecord()
    {
        assertTrue(Species.GIANT_MORAY.massKilograms(300.0) < 30.1);
        assertTrue(Species.WEST_INDIAN_OCEAN_COELACANTH.massKilograms(200.0) < 95.1);
        assertTrue(Species.HOGFISH.massKilograms(91.0) < 11.1);
        assertTrue(Species.GIANT_MANTA_RAY.massKilograms(700.0) < 3001.0);
        assertFalse(Species.GIANT_MANTA_RAY.isHuge());
    }

    @Test
    void largeHogfishAndMandarinfishAreMales()
    {
        assertTrue(Species.HOGFISH.isMale(60.0) && !Species.HOGFISH.isMale(35.0));
        assertTrue(Species.MANDARINFISH.isMale(6.5) && !Species.MANDARINFISH.isMale(5.0));
        assertTrue(Species.BLUE_GREEN_CHROMIS.isMale(9.0) && !Species.BLUE_GREEN_CHROMIS.isMale(6.5));
    }

    @Test
    void moreAnimalsOfCoolAndOpenSeasWeighWhatTheirCurvesSay()
    {
        assertEquals(0.554, Species.EDIBLE_CRAB.massKilograms(15.0), 0.0111);
        assertEquals(60.75, Species.HAWKSBILL_TURTLE.massKilograms(78.0), 1.215);
        assertEquals(0.223, Species.MACKEREL_ICEFISH.massKilograms(33.0), 0.0045);
        assertEquals(0.813, Species.EUROPEAN_HAKE.massKilograms(47.0), 0.0163);
        assertEquals(10.12, Species.GREATER_AMBERJACK.massKilograms(95.0), 0.202);
        assertEquals(0.537, Species.BALLAN_WRASSE.massKilograms(35.0), 0.0107);
        assertEquals(0.151, Species.WHITING.massKilograms(27.0), 0.0030);
        assertEquals(7.20, Species.ROOSTERFISH.massKilograms(85.0), 0.144);
        assertEquals(0.282, Species.TUB_GURNARD.massKilograms(32.0), 0.0056);
        assertEquals(4.60, Species.EUROPEAN_CONGER.massKilograms(140.0), 0.092);
        assertEquals(0.761, Species.BLACK_ROCKFISH.massKilograms(38.0), 0.0152);
        assertEquals(0.267, Species.BLACK_SEABREAM.massKilograms(27.0), 0.0053);
        assertEquals(113.15, Species.SWORDFISH.massKilograms(240.0), 2.263);
        assertEquals(4.72, Species.ATLANTIC_SALMON.massKilograms(74.0), 0.094);
        assertEquals(1.76, Species.GIANT_CUTTLEFISH.massKilograms(28.0), 0.035);
        assertEquals(24.41, Species.ATLANTIC_HALIBUT.massKilograms(125.0), 0.488);
        assertEquals(1.50, Species.AUSTRALASIAN_SNAPPER.massKilograms(42.0), 0.030);
        assertEquals(237.22, Species.OCEAN_SUNFISH.massKilograms(170.0), 4.744);
        assertEquals(2.08, Species.THORNBACK_RAY.massKilograms(48.0), 0.042);
        assertEquals(23.40, Species.INDO_PACIFIC_SAILFISH.massKilograms(230.0), 0.468);
        assertEquals(3001.64, Species.ORCA.massKilograms(600.0), 60.033);
        assertEquals(6.89, Species.CHINOOK_SALMON.massKilograms(82.0), 0.138);
        assertEquals(6.82, Species.MONKFISH.massKilograms(85.0), 0.136);
        assertEquals(3197.62, Species.BASKING_SHARK.massKilograms(720.0), 63.952);
    }

    /** The curves of FishBase, and estimates through published lengths and weights for the whales, both rays, the crab and the octopus. */
    @Test
    void animalsOfFarWatersWeighWhatIsPublished()
    {
        assertEquals(5.74, Species.CHUM_SALMON.massKilograms(64.0), 0.115);
        assertEquals(9.46, Species.COBIA.massKilograms(105.0), 0.189);
        assertEquals(10.08, Species.LAKE_STURGEON.massKilograms(115.0), 0.202);
        assertEquals(0.157, Species.JAPANESE_EEL.massKilograms(50.0), 0.0031);
        assertEquals(119.09, Species.GIANT_FRESHWATER_STINGRAY.massKilograms(140.0), 2.382);
        assertEquals(12.09, Species.BAT_RAY.massKilograms(95.0), 0.242);
        assertEquals(18894.20, Species.HUMPBACK_WHALE.massKilograms(1300.0), 377.884);
        assertEquals(219.59, Species.BOTTLENOSE_DOLPHIN.massKilograms(265.0), 4.392);
        assertEquals(878.83, Species.BELUGA_WHALE.massKilograms(385.0), 17.577);
        assertEquals(908.80, Species.NARWHAL.massKilograms(400.0), 18.176);
        assertEquals(0.770, Species.DUNGENESS_CRAB.massKilograms(16.0), 0.0154);
        assertEquals(0.0222, Species.GREATER_BLUE_RINGED_OCTOPUS.massKilograms(10.0), 0.00044);
        assertEquals(2.20, Species.ROHU.massKilograms(58.0), 0.044);
        assertEquals(0.274, Species.SHARPSNOUT_SEABREAM.massKilograms(27.0), 0.0055);
        assertEquals(1.20, Species.CANARY_ROCKFISH.massKilograms(44.0), 0.024);
        assertEquals(0.723, Species.ARCTIC_CHAR.massKilograms(45.0), 0.0145);
        assertEquals(0.121, Species.WEEDY_SEADRAGON.massKilograms(30.0), 0.0024);
        assertEquals(0.179, Species.BLACK_CRAPPIE.massKilograms(24.0), 0.0036);
        assertEquals(0.000404, Species.CARDINAL_TETRA.massKilograms(3.2), 0.0000081);
        assertEquals(0.750, Species.ELECTRIC_CATFISH.massKilograms(42.0), 0.0150);
        assertEquals(0.00751, Species.AFRICAN_BUTTERFLYFISH.massKilograms(8.5), 0.000150);
        assertEquals(1.36, Species.SPOTTED_SARATOGA.massKilograms(60.0), 0.027);
        assertEquals(0.309, Species.SOOTY_GRUNTER.massKilograms(28.0), 0.0062);
        assertEquals(0.0908, Species.BALA_SHARK.massKilograms(22.0), 0.00182);
    }

    @Test
    void theLargestOfFarWatersStayWithinTheHeaviestOnRecord()
    {
        assertTrue(Species.COBIA.massKilograms(200.0) < 68.1);
        assertTrue(Species.LAKE_STURGEON.massKilograms(274.0) < 125.1);
        assertTrue(Species.JAPANESE_EEL.massKilograms(150.0) < 2.0);
        assertTrue(Species.ROHU.massKilograms(200.0) < 45.1);
        assertTrue(Species.HUMPBACK_WHALE.massKilograms(1800.0) < 41001.0);
        assertEquals(82.2, Species.BAT_RAY.massKilograms(180.0), 1.0);
        assertEquals(600.0, Species.GIANT_FRESHWATER_STINGRAY.massKilograms(240.0), 5.0);
        assertEquals(2.0, Species.DUNGENESS_CRAB.massKilograms(22.0), 0.05);
        assertEquals(1500.0, Species.BELUGA_WHALE.massKilograms(460.0), 10.0);
        assertEquals(650.0, Species.BOTTLENOSE_DOLPHIN.massKilograms(380.0), 10.0);
    }

    /** Only the humpback is a giant by its length. The smaller whales are not. */
    @Test
    void onlyTheHumpbackOfTheNewWhalesIsHuge()
    {
        assertTrue(Species.HUMPBACK_WHALE.isHuge());
        assertFalse(Species.BELUGA_WHALE.isHuge() || Species.NARWHAL.isHuge() || Species.BOTTLENOSE_DOLPHIN.isHuge());
        for (FishBiology whale : List.of(Species.HUMPBACK_WHALE, Species.BELUGA_WHALE, Species.NARWHAL, Species.BOTTLENOSE_DOLPHIN))
            assertTrue(whale.isSpared());
    }

    @Test
    void largeNarwhalsSalmonAndCharAreMales()
    {
        assertTrue(Species.NARWHAL.isMale(470.0) && !Species.NARWHAL.isMale(400.0));
        assertTrue(Species.CHUM_SALMON.isMale(75.0) && !Species.CHUM_SALMON.isMale(60.0));
        assertTrue(Species.ARCTIC_CHAR.isMale(60.0) && !Species.ARCTIC_CHAR.isMale(40.0));
    }

    /** The length-weight relationships of FishBase at the usual length of each. */
    @Test
    void fishOfTheFourInlandRealmsWeighWhatFishBaseSays()
    {
        assertEquals(1.953, Species.EMPEROR_CICHLID.massKilograms(52.0), 0.039);
        assertEquals(0.03127, Species.CUCKOO_CATFISH.massKilograms(14.0), 0.00063);
        assertEquals(0.004861, Species.PRINCESS_CICHLID.massKilograms(7.0), 9.7E-5);
        assertEquals(0.0195, Species.WHITE_SPOTTED_CICHLID.massKilograms(10.0), 0.00039);
        assertEquals(0.008686, Species.SARDINE_CICHLID.massKilograms(8.5), 0.00017);
        assertEquals(0.2604, Species.AUSTRALIAN_BASS.massKilograms(27.0), 0.0052);
        assertEquals(0.5374, Species.SILVER_PERCH.massKilograms(32.0), 0.011);
        assertEquals(0.04047, Species.SPANGLED_PERCH.massKilograms(14.0), 0.00081);
        assertEquals(0.006243, Species.BOESEMANS_RAINBOWFISH.massKilograms(8.0), 0.00012);
        assertEquals(0.004062, Species.PURPLE_SPOTTED_GUDGEON.massKilograms(7.5), 8.1E-5);
        assertEquals(2.801, Species.COHO_SALMON.massKilograms(61.0), 0.056);
        assertEquals(1.844, Species.PINK_SALMON.massKilograms(49.0), 0.037);
        assertEquals(0.2785, Species.HUMPBACK_CHUB.massKilograms(28.0), 0.0056);
        assertEquals(0.06074, Species.GOLDEN_TROUT.massKilograms(18.0), 0.0012);
        assertEquals(0.204, Species.SACRAMENTO_PERCH.massKilograms(24.0), 0.0041);
        assertEquals(2.046, Species.CHINESE_SUCKER.massKilograms(54.0), 0.041);
        assertEquals(0.002036, Species.PARADISE_FISH.massKilograms(5.5), 4.1E-5);
        assertEquals(0.0003016, Species.WHITE_CLOUD_MOUNTAIN_MINNOW.massKilograms(3.0), 6E-6);
        assertEquals(5.42, Species.YELLOWCHEEK.massKilograms(85.0), 0.11);
        assertEquals(0.04081, Species.YELLOW_CATFISH.massKilograms(17.0), 0.00082);
    }

    @Test
    void theLargestOfTheFourInlandRealmsStayWithinTheHeaviestOnRecord()
    {
        assertTrue(Species.EMPEROR_CICHLID.massKilograms(80.0) < 4.51);
        assertTrue(Species.COHO_SALMON.massKilograms(108.0) < 15.21);
        assertTrue(Species.PINK_SALMON.massKilograms(76.0) < 7.01);
        assertTrue(Species.SACRAMENTO_PERCH.massKilograms(61.0) < 3.61);
        assertTrue(Species.CHINESE_SUCKER.massKilograms(68.0) < 4.01);
        assertTrue(Species.YELLOWCHEEK.massKilograms(200.0) < 40.1);
        assertTrue(Species.YELLOW_CATFISH.massKilograms(34.5) < 0.301);
    }

    @Test
    void grownMalesOfTheFourInlandRealmsWearTheirColours()
    {
        assertTrue(Species.SARDINE_CICHLID.isMale(10.0) && !Species.SARDINE_CICHLID.isMale(8.0));
        assertTrue(Species.BOESEMANS_RAINBOWFISH.isMale(10.0) && !Species.BOESEMANS_RAINBOWFISH.isMale(7.0));
        assertTrue(Species.COHO_SALMON.isMale(70.0) && !Species.COHO_SALMON.isMale(55.0));
        assertTrue(Species.PINK_SALMON.isMale(55.0) && !Species.PINK_SALMON.isMale(45.0));
        assertTrue(Species.CHINESE_SUCKER.isMale(62.0) && !Species.CHINESE_SUCKER.isMale(50.0));
        assertTrue(Species.PARADISE_FISH.isMale(7.0) && !Species.PARADISE_FISH.isMale(5.0));
    }

    /** Published weights, and what sets these animals apart from fish. */
    @Test
    void smallAnimalsThatAreNoFish()
    {
        assertEquals(0.270, Species.NOBLE_CRAYFISH.massKilograms(17.0), 0.01);
        assertTrue(Species.NOBLE_CRAYFISH.isMale(16.0) && !Species.NOBLE_CRAYFISH.isMale(11.0));
        assertEquals(0.749, Species.EUROPEAN_POND_TURTLE.massKilograms(15.5), 0.02);
        assertEquals(0.0030, Species.ALPINE_NEWT.massKilograms(9.0), 0.0003);
        assertEquals(0.231, Species.EUROPEAN_SQUID.massKilograms(20.0), 0.01);
        assertTrue(Species.ALPINE_NEWT.isSpared() && Species.EUROPEAN_POND_TURTLE.isSpared() && !Species.NOBLE_CRAYFISH.isSpared());
        for (FishBiology crustacean : List.of(Species.NOBLE_CRAYFISH, Species.COMMON_PRAWN))
            assertTrue(crustacean.body().isCrustacean() && crustacean.body().fleesBackwards());
        assertTrue(Species.NOBLE_CRAYFISH.body().walksOnLand() && !Species.COMMON_PRAWN.body().walksOnLand());
    }

    /** Published weights, and what sets animals of the seabed apart. */
    @Test
    void animalsOfTheSeabed()
    {
        assertEquals(6.0, Species.EUROPEAN_LOBSTER.massKilograms(65.0), 0.12);
        assertEquals(0.455, Species.EUROPEAN_SPINY_LOBSTER.massKilograms(24.0), 0.01);
        assertEquals(0.129, Species.ANTARCTIC_SEA_URCHIN.massKilograms(7.0), 0.003);
        assertEquals(0.340, Species.TUBULAR_SEA_CUCUMBER.massKilograms(25.0), 0.007);
        assertEquals(4.8, Species.ATLANTIC_HORSESHOE_CRAB.massKilograms(60.0), 0.1);
        assertEquals(0.864, Species.SNOW_CRAB.massKilograms(13.7), 0.017);
        assertTrue(Species.EUROPEAN_LOBSTER.isMale(45.0) && !Species.EUROPEAN_LOBSTER.isMale(30.0));
        assertTrue(Species.SNOW_CRAB.isMale(12.0) && !Species.SNOW_CRAB.isMale(9.0));
        assertTrue(Species.CROWN_OF_THORNS_STARFISH.venom() > 0);
        for (FishBiology creeper : List.of(Species.PURPLE_SEA_URCHIN, Species.TUBULAR_SEA_CUCUMBER, Species.CROWN_OF_THORNS_STARFISH))
            assertTrue(creeper.body().creeps());
        for (FishBiology walker : List.of(Species.ATLANTIC_HORSESHOE_CRAB, Species.COMMON_HERMIT_CRAB, Species.GIANT_ISOPOD))
            assertTrue(walker.body().isCrustacean() && walker.body().gait() == Gait.AHEAD);
    }

    /** Published weights, and what sets snails apart from others that creep. */
    @Test
    void snailsCarryTheirShell()
    {
        assertEquals(0.0388, Species.GEOGRAPHIC_CONE_SNAIL.massKilograms(10.5), 0.001);
        assertEquals(0.228, Species.QUEEN_CONCH.massKilograms(22.0), 0.005);
        for (FishBiology snail : List.of(Species.GEOGRAPHIC_CONE_SNAIL, Species.TRITONS_TRUMPET, Species.QUEEN_CONCH, Species.COMMON_WHELK))
        {
            assertTrue(snail.body().creeps() && snail.body().withdraws() && snail.body().gait() == Gait.AHEAD);
            assertTrue(snail.body().foodClass() == Food.MOLLUSCS && !snail.body().isDistasteful() && !snail.body().hasMeat());
        }
        assertTrue(Species.GEOGRAPHIC_CONE_SNAIL.venom() > Species.CROWN_OF_THORNS_STARFISH.venom() && Species.TRITONS_TRUMPET.venom() == FishBiology.NOT_VENOMOUS);
    }

    @Test
    void dangerousAnimalsAreAsHeavyAndAsDangerousAsTheyShouldBe()
    {
        // Females weigh 1.8 kg at 142 cm, males 600 g at 87.5 cm.
        assertEquals(1.8, Species.YELLOW_LIPPED_SEA_KRAIT.massKilograms(142.0), 0.03);
        assertEquals(0.6, Species.YELLOW_LIPPED_SEA_KRAIT.massKilograms(87.5), 0.02);
        assertEquals(0.140, Species.STRIPED_EEL_CATFISH.massKilograms(25.0), 0.002);
        assertEquals(0.0445, Species.ASIAN_STINGING_CATFISH.massKilograms(20.0), 0.001);
        assertEquals(0.522, Species.SILVER_CHEEKED_TOADFISH.massKilograms(40.0), 0.01);
        assertEquals(9.0, Species.SILVER_CHEEKED_TOADFISH.massKilograms(110.0), 0.01);
        for (FishBiology snake : List.of(Species.YELLOW_BELLIED_SEA_SNAKE, Species.YELLOW_LIPPED_SEA_KRAIT))
            assertTrue(snake.bitesWithVenom() && snake.isSpared() && snake.body().hasLungs());
        assertTrue(Species.YELLOW_LIPPED_SEA_KRAIT.body().walksOnLand() && !Species.YELLOW_BELLIED_SEA_SNAKE.body().walksOnLand());
        // The venom of these is on their spines, and that of the others in their flesh.
        for (FishBiology catfish : List.of(Species.STRIPED_EEL_CATFISH, Species.ASIAN_STINGING_CATFISH))
            assertTrue(catfish.venom() > 0 && !catfish.bitesWithVenom() && !catfish.poisonous());
        for (FishBiology poisonous : List.of(Species.ROUGH_SKINNED_NEWT, Species.SILVER_CHEEKED_TOADFISH))
            assertTrue(poisonous.poisonous() && poisonous.venom() == FishBiology.NOT_VENOMOUS);
        assertEquals(Sting.SEVERE, Species.IRUKANDJI_JELLYFISH.tentacles().sting());
    }

    /** Published weights, and which body plan does what. */
    @Test
    void crustaceansOfTheSea()
    {
        assertEquals(0.440, Species.GIANT_TIGER_PRAWN.massKilograms(36.3), 0.009);
        assertEquals(1.5, Species.MEDITERRANEAN_SLIPPER_LOBSTER.massKilograms(45.0), 0.03);
        assertEquals(19.0, Species.JAPANESE_SPIDER_CRAB.massKilograms(38.0), 0.4);
        assertEquals(12.7, Species.RED_KING_CRAB.massKilograms(28.0), 0.25);
        assertEquals(2.9, Species.RED_KING_CRAB.massKilograms(17.0), 0.1);
        assertEquals(0.5, Species.BLUE_CRAB.massKilograms(27.2), 0.001);
        for (FishBiology prawn : List.of(Species.GIANT_TIGER_PRAWN, Species.BROWN_SHRIMP))
            assertTrue(prawn.body().isCrustacean() && prawn.body().digs() && prawn.body().fleesBackwards());
        for (FishBiology cleaner : List.of(Species.SKUNK_CLEANER_SHRIMP, Species.BANDED_CORAL_SHRIMP))
            assertTrue(cleaner.cleans() && !cleaner.body().digs());
        assertTrue(Species.BLUE_CRAB.body().isCrustacean() && !Species.BLUE_CRAB.body().walksOnLand());
        assertTrue(Species.GIANT_ANTARCTIC_SEA_SPIDER.body().creeps() && !Species.GIANT_ANTARCTIC_SEA_SPIDER.body().isCrustacean());
        assertTrue(Species.GIANT_ANTARCTIC_SEA_SPIDER.body().gait() == Gait.AHEAD && !Species.GIANT_ANTARCTIC_SEA_SPIDER.body().hasTubeFeet());
        assertTrue(Species.TUBULAR_SEA_CUCUMBER.body().hasTubeFeet());
    }

    /** Weights follow the length-weight relationships of FishBase. */
    @Test
    void animalsOfTheCoolCoastsWeighWhatTheyShould()
    {
        assertEquals(0.1479, Species.SOUTHERN_BLUE_DEVIL.massKilograms(26.0), 0.003);
        assertEquals(0.06395, Species.SENATOR_WRASSE.massKilograms(17.0), 0.0013);
        assertEquals(15.33, Species.SPOTTED_WOBBEGONG.massKilograms(130.0), 0.31);
        assertEquals(0.2755, Species.KING_GEORGE_WHITING.massKilograms(35.0), 0.0055);
        assertEquals(0.08364, Species.MADO.massKilograms(16.0), 0.0017);
        assertEquals(0.04497, Species.PINECONEFISH.massKilograms(13.0), 0.0009);
        assertEquals(0.9647, Species.BARRED_KNIFEJAW.massKilograms(36.0), 0.019);
        assertEquals(0.09902, Species.PACIFIC_SAURY.massKilograms(29.0), 0.002);
        assertEquals(1.305, Species.OLIVE_FLOUNDER.massKilograms(50.0), 0.026);
        assertEquals(0.132, Species.THREADSAIL_FILEFISH.massKilograms(18.0), 0.0026);
        assertTrue(Species.KING_GEORGE_WHITING.massKilograms(72.0) < 4.81);
        assertTrue(Species.BARRED_KNIFEJAW.massKilograms(80.0) < 6.41);
        assertTrue(Species.PACIFIC_SAURY.massKilograms(40.0) < 0.181);
        assertTrue(Species.OLIVE_FLOUNDER.massKilograms(103.0) < 9.11);
    }

    @Test
    void grownMalesOfTheCoolCoastsLookDifferent()
    {
        assertTrue(Species.SENATOR_WRASSE.isMale(24.0) && !Species.SENATOR_WRASSE.isMale(17.0));
        assertTrue(Species.BARRED_KNIFEJAW.isMale(60.0) && !Species.BARRED_KNIFEJAW.isMale(36.0));
        assertTrue(Species.THREADSAIL_FILEFISH.isMale(25.0) && !Species.THREADSAIL_FILEFISH.isMale(18.0));
    }

    /** Published weights: krill, the snowtrout of a study from Nepal and the greatest ones of FishBase. */
    @Test
    void animalsOfTheThinRegionsWeighWhatTheyShould()
    {
        assertEquals(0.002, Species.ANTARCTIC_KRILL.massKilograms(6.0), 0.0001);
        assertEquals(1.5, Species.SNOW_TROUT.massKilograms(48.0), 0.2);
        assertEquals(0.287, Species.DWARF_SNAKEHEAD.massKilograms(32.9), 0.02);
        assertTrue(Species.SPOTTED_SORUBIM.massKilograms(182.0) < 100.0);
        assertTrue(Species.SMALLMOUTH_YELLOWFISH.massKilograms(50.0) < 7.84);
        assertTrue(Species.ORANGE_RIVER_MUDFISH.massKilograms(50.0) < 3.84);
        assertTrue(Species.ROCK_CATFISH.massKilograms(30.0) < 1.0);
    }

    @Test
    void grownMalesOfTheDevilsHoleAndOfAfricanWeedsWearTheirColours()
    {
        for (FishBiology fish : List.of(Species.DEVILS_HOLE_PUPFISH, Species.SOUTHERN_MOUTHBROODER))
            assertTrue(fish.isMale(fish.maleExample()) && !fish.isMale(fish.femaleExample()), fish.scientificName());
    }

    @Test
    void krillShootsAwayBackwards()
    {
        assertTrue(Species.ANTARCTIC_KRILL.body().isCrustacean() && Species.ANTARCTIC_KRILL.body().fleesBackwards());
    }

    /** Published weights: the relationships and the heaviest ones of FishBase, newts and porpoises. */
    @Test
    void animalsOfFranceAndGermanyWeighWhatTheyShould()
    {
        assertEquals(0.65, Species.IDE.massKilograms(40.0), 0.03);
        assertEquals(0.263, Species.EUROPEAN_FLOUNDER.massKilograms(30.0), 0.01);
        assertEquals(0.0641, Species.EUROPEAN_PILCHARD.massKilograms(20.0), 0.002);
        assertEquals(0.161, Species.COMMON_PANDORA.massKilograms(25.0), 0.005);
        assertEquals(0.008, Species.GREAT_CRESTED_NEWT.massKilograms(13.5), 0.002);
        assertEquals(60.0, Species.HARBOUR_PORPOISE.massKilograms(160.0), 1.0);
        assertTrue(Species.IDE.massKilograms(85.0) < 5.51 && Species.ALLIS_SHAD.massKilograms(83.0) < 4.01);
        assertTrue(Species.EUROPEAN_FLOUNDER.massKilograms(60.0) < 2.91 && Species.COMMON_PANDORA.massKilograms(60.0) < 3.21);
        assertTrue(Species.ATLANTIC_STARGAZER.massKilograms(56.4) < 0.941);
    }

    @Test
    void crestedNewtsAndDragonetsShowTheirSex()
    {
        assertTrue(Species.GREAT_CRESTED_NEWT.isMale(12.0) && !Species.GREAT_CRESTED_NEWT.isMale(15.0));
        assertTrue(Species.COMMON_DRAGONET.isMale(25.0) && !Species.COMMON_DRAGONET.isMale(15.0));
    }

    /** Greatest weights of FishBase, and the weight of the greatest opah that was checked. */
    @Test
    void strangeFishWeighWhatTheyShould()
    {
        assertEquals(89.0, Species.OPAH.massKilograms(163.0), 6.0);
        assertEquals(0.055, Species.ATLANTIC_HAGFISH.massKilograms(35.0), 0.003);
        assertTrue(Species.SEA_LAMPREY.massKilograms(120.0) < 2.51);
        assertTrue(Species.RABBIT_FISH.massKilograms(150.0) < 2.51);
        assertTrue(Species.LIVE_SHARKSUCKER.massKilograms(110.0) < 2.31);
        assertTrue(Species.GIANT_OARFISH.massKilograms(800.0) < 272.1);
        assertTrue(Species.COMMON_THRESHER.massKilograms(573.0) < 348.1);
    }

    @Test
    void grownMalesOfTheRabbitFishAreTheSmallerOnes()
    {
        assertTrue(Species.RABBIT_FISH.isMale(70.0) && !Species.RABBIT_FISH.isMale(100.0));
    }

    @Test
    void theMegamouthIsAGiantThatNobodyCarriesHome()
    {
        assertTrue(Species.MEGAMOUTH_SHARK.isHuge() && Species.MEGAMOUTH_SHARK.isSpared());
        assertFalse(Species.COMMON_THRESHER.isHuge() || Species.GIANT_OARFISH.isHuge());
    }

    /** Weights follow the length-weight relationships of FishBase, and none exceeds the heaviest on record. */
    @Test
    void famousFishWeighWhatTheyShould()
    {
        assertEquals(1.83, Species.COMMON_CARP.massKilograms(50.0), 0.05);
        assertEquals(0.376, Species.COMMON_SOLE.massKilograms(35.0), 0.01);
        assertEquals(2.71, Species.NORTHERN_RED_SNAPPER.massKilograms(60.0), 0.06);
        assertEquals(61.8, Species.OCEANIC_WHITETIP_SHARK.massKilograms(200.0), 1.5);
        // Grown ones mostly weigh 91 to 159 kg.
        assertEquals(109.5, Species.SAND_TIGER_SHARK.massKilograms(250.0), 3.0);
        assertTrue(Species.COMMON_CARP.massKilograms(129.0) < 40.2);
        assertTrue(Species.COMMON_SOLE.massKilograms(70.0) < 3.1);
        assertTrue(Species.ATLANTIC_BLUE_MARLIN.massKilograms(500.0) < 819.0);
        assertTrue(Species.OCEANIC_WHITETIP_SHARK.massKilograms(400.0) < 168.0);
        assertTrue(Species.NORTHERN_RED_SNAPPER.massKilograms(100.0) < 22.9);
    }

    /** Published weights: averages of both sexes, the heaviest on record, or those the accounts of the species give for a length. */
    @Test
    void largeAnimalsOfRiversWeighWhatTheyShould()
    {
        assertEquals(400.0, Species.WEST_INDIAN_MANATEE.massKilograms(300.0), 5.0);
        assertTrue(Species.WEST_INDIAN_MANATEE.massKilograms(460.0) < 1655.0);
        assertEquals(100.0, Species.AMAZON_RIVER_DOLPHIN.massKilograms(200.0), 3.0);
        assertEquals(154.0, Species.AMAZON_RIVER_DOLPHIN.massKilograms(232.0), 3.0);
        assertEquals(108.0, Species.GANGES_RIVER_DOLPHIN.massKilograms(267.0), 1.0);
        assertEquals(59.0, Species.CHINESE_GIANT_SALAMANDER.massKilograms(180.0), 1.0);
        assertEquals(2.5, Species.HELLBENDER.massKilograms(74.0), 0.1);
        assertEquals(0.0175, Species.OLM.massKilograms(24.0), 0.001);
        assertEquals(4.93, Species.AFRICAN_SOFTSHELL_TURTLE.massKilograms(40.7), 0.1);
        assertEquals(30.0, Species.AFRICAN_SOFTSHELL_TURTLE.massKilograms(79.8), 0.5);
        assertEquals(8.0, Species.ALLIGATOR_SNAPPING_TURTLE.massKilograms(33.0), 0.2);
        assertEquals(80.0, Species.ALLIGATOR_SNAPPING_TURTLE.massKilograms(80.8), 1.0);
        assertEquals(22.0, Species.PIG_NOSED_TURTLE.massKilograms(57.0), 0.3);
        assertEquals(90.0, Species.ARRAU_TURTLE.massKilograms(108.0), 1.0);
    }

    @Test
    void largeAnimalsOfRiversBreatheAsTheyDoInNature()
    {
        for (FishBiology animal : List.of(Species.WEST_INDIAN_MANATEE, Species.AMAZON_RIVER_DOLPHIN, Species.GANGES_RIVER_DOLPHIN, Species.CHINESE_GIANT_SALAMANDER, Species.CHINESE_SOFTSHELL_TURTLE,
            Species.AFRICAN_SOFTSHELL_TURTLE, Species.ALLIGATOR_SNAPPING_TURTLE, Species.PIG_NOSED_TURTLE, Species.ARRAU_TURTLE))
            assertTrue(animal.breathInterval() != FishBiology.BREATHES_WATER && animal.body().hasLungs() && animal.isSpared(), animal.scientificName());
        for (FishBiology animal : List.of(Species.HELLBENDER, Species.OLM))
            assertTrue(animal.breathInterval() == FishBiology.BREATHES_WATER && animal.isSpared(), animal.scientificName());
        assertFalse(Species.WEST_INDIAN_MANATEE.isHuge() || Species.AMAZON_RIVER_DOLPHIN.isHuge());
    }

    @Test
    void lengthTellsTheSexesOfRiverDolphinsAndArrauTurtles()
    {
        assertTrue(Species.AMAZON_RIVER_DOLPHIN.isMale(232.0) && !Species.AMAZON_RIVER_DOLPHIN.isMale(200.0));
        assertTrue(Species.ARRAU_TURTLE.isMale(45.0) && !Species.ARRAU_TURTLE.isMale(67.0) && !Species.ARRAU_TURTLE.hasDwarfMales());
    }

    /** Published weights: the squids of the Gulf of California, turtles nesting in French Guiana and the largest ones on record. */
    @Test
    void animalsOfTheOpenSeaWeighWhatTheyShould()
    {
        assertEquals(12.1, Species.HUMBOLDT_SQUID.massKilograms(70.0), 0.3);
        assertEquals(65.0, Species.HUMBOLDT_SQUID.massKilograms(120.0), 1.0E-6);
        assertEquals(275.0, Species.GIANT_SQUID.massKilograms(225.0), 3.0);
        assertEquals(495.0, Species.COLOSSAL_SQUID.massKilograms(250.0), 5.0);
        assertEquals(339.3, Species.LEATHERBACK_TURTLE.massKilograms(154.0), 5.0);
        assertEquals(650.0, Species.LEATHERBACK_TURTLE.massKilograms(213.0), 1.0E-6);
        assertEquals(1.7, Species.CHAMBERED_NAUTILUS.massKilograms(22.2), 0.05);
    }

    @Test
    void bodiesOfTheOpenSeaDifferInInkAndFlight()
    {
        for (FishBiology inked : List.of(Species.GIANT_SQUID, Species.HUMBOLDT_SQUID, Species.COLOSSAL_SQUID, Species.GREATER_ARGONAUT))
            assertTrue(inked.body().hasInk() && inked.body().fleesBackwards(), inked.scientificName());
        assertTrue(Species.CHAMBERED_NAUTILUS.body().fleesBackwards() && !Species.CHAMBERED_NAUTILUS.body().hasInk());
        for (FishBiology rower : List.of(Species.VAMPIRE_SQUID, Species.DUMBO_OCTOPUS))
            assertTrue(rower.body().isCephalopod() && !rower.body().hasInk() && !rower.body().fleesBackwards(), rower.scientificName());
        for (FishBiology jelly : List.of(Species.MELON_COMB_JELLY, Species.SEA_ANGEL, Species.PYROSOME))
            assertTrue(jelly.body().isJelly() && jelly.tentacles() == null, jelly.scientificName());
        assertEquals(Sting.PAINFUL, Species.BLUE_SEA_DRAGON.tentacles().sting());
        assertTrue(Species.BLUE_SEA_DRAGON.body().drifts() && !Species.BLUE_SEA_DRAGON.body().isJelly());
    }

    /** Only the dwarfs among argonauts are males. */
    @Test
    void argonautMalesAreDwarfs()
    {
        assertTrue(Species.GREATER_ARGONAUT.isMale(2.0) && !Species.GREATER_ARGONAUT.isMale(12.0));
        assertTrue(Species.GREATER_ARGONAUT.isMale(Species.GREATER_ARGONAUT.maleExample()) && !Species.GREATER_ARGONAUT.isMale(Species.GREATER_ARGONAUT.femaleExample()));
    }

    /** Without it the game shows them in black and purple, and so did the male of the Japanese spider crab. */
    @Test
    void malesAndYoungOfOtherColoursHaveTheirTexture() throws IllegalAccessException
    {
        for (Field field : Species.class.getFields())
        {
            if (!(field.get(null) instanceof FishBiology fish))
                continue;
            String texture = "/assets/waterwildlife/textures/entity/" + field.getName().toLowerCase(Locale.ROOT);
            assertTrue(!fish.hasMaleColours() || getClass().getResource(texture + "_male.png") != null, field.getName());
            assertTrue(!fish.hasYoungColours() || getClass().getResource(texture + "_young.png") != null, field.getName());
        }
    }

    /** What FishBase's relationships give at the usual lengths. */
    @Test
    void moreMediterraneanSeabreamsWeighWhatFishBaseSays()
    {
        assertEquals(0.0315, Species.ANNULAR_SEABREAM.massKilograms(13.0), 0.0006);
        assertEquals(0.0390, Species.BLOTCHED_PICAREL.massKilograms(15.0), 0.0008);
        assertEquals(0.3396, Species.SAND_STEENBRAS.massKilograms(30.0), 0.0068);
        assertEquals(0.5175, Species.ZEBRA_SEABREAM.massKilograms(35.0), 0.0104);
        assertEquals(0.6067, Species.RED_PORGY.massKilograms(35.0), 0.0121);
        assertEquals(0.2059, Species.AXILLARY_SEABREAM.massKilograms(25.0), 0.0041);
        assertEquals(0.3355, Species.BLACKSPOT_SEABREAM.massKilograms(30.0), 0.0067);
        assertTrue(Species.BLOTCHED_PICAREL.isMale(20.0) && !Species.BLOTCHED_PICAREL.isMale(15.0));
    }

    @Test
    void moreMediterraneanWrassesWeighWhatWasPublished()
    {
        assertEquals(0.00758, Species.OCELLATED_WRASSE.massKilograms(8.0), 0.00015);
        assertEquals(0.01901, Species.FIVE_SPOTTED_WRASSE.massKilograms(12.0), 0.00038);
        assertEquals(0.01412, Species.GREY_WRASSE.massKilograms(10.0), 0.00028);
        assertEquals(0.45842, Species.GREEN_WRASSE.massKilograms(35.0), 0.00917);
        assertEquals(0.45842, Species.BROWN_WRASSE.massKilograms(35.0), 0.00917);
        assertEquals(0.06622, Species.PEARLY_RAZORFISH.massKilograms(18.0), 0.00132);
        for (FishBiology nesting : List.of(Species.OCELLATED_WRASSE, Species.FIVE_SPOTTED_WRASSE, Species.GREY_WRASSE))
        {
            assertTrue(nesting.isMale(nesting.maleLength()) && !nesting.isMale(nesting.typicalLength()));
        }
        // It sleeps in the sand, although it is built like any other fish.
        assertTrue(Species.PEARLY_RAZORFISH.digs() && !Species.PEARLY_RAZORFISH.body().digs() && !Species.GREEN_WRASSE.digs());
    }

    @Test
    void smallMediterraneanBottomFishWeighWhatWasPublished()
    {
        assertEquals(0.04419, Species.TOMPOT_BLENNY.massKilograms(15.0), 0.00088);
        assertEquals(0.00095, Species.SPHINX_BLENNY.massKilograms(5.0), 0.00002);
        assertEquals(0.01672, Species.RED_MOUTHED_GOBY.massKilograms(12.0), 0.00033);
        assertEquals(0.06119, Species.GIANT_GOBY.massKilograms(17.0), 0.00122);
        assertEquals(0.00326, Species.INCOGNITO_GOBY.massKilograms(7.0), 0.00007);
        assertEquals(0.00309, Species.BROADNOSED_PIPEFISH.massKilograms(19.0), 0.00006);
        for (FishBiology nesting : List.of(Species.TOMPOT_BLENNY, Species.SPHINX_BLENNY))
        {
            assertTrue(nesting.isMale(nesting.maleLength()) && !nesting.isMale(nesting.typicalLength()));
        }
    }

    @Test
    void fishOfMediterraneanRocksWeighWhatWasPublished()
    {
        assertEquals(0.06872, Species.COMBER.massKilograms(20.0), 0.00137);
        assertEquals(0.05841, Species.BLACK_SCORPIONFISH.massKilograms(16.0), 0.00117);
        assertEquals(0.34774, Species.FORKBEARD.massKilograms(32.0), 0.00695);
        assertEquals(0.57639, Species.GREY_TRIGGERFISH.massKilograms(34.0), 0.01153);
        assertEquals(8.09417, Species.WRECKFISH.massKilograms(85.0), 0.16188);
    }

    @Test
    void raysAndFishOfMediterraneanSandWeighWhatWasPublished()
    {
        assertEquals(1.41086, Species.MARBLED_ELECTRIC_RAY.massKilograms(29.0), 0.02822);
        assertEquals(4.34639, Species.COMMON_EAGLE_RAY.massKilograms(65.0), 0.08693);
        assertEquals(0.20850, Species.FLYING_GURNARD.massKilograms(28.0), 0.00417);
        assertEquals(23.31581, Species.ANGELSHARK.massKilograms(130.0), 0.46632);
        // The smallest grown females of Languedoc were 73 cm wide and weighed 6.1 kg.
        assertEquals(6.1, Species.COMMON_EAGLE_RAY.massKilograms(73.0), 0.15);
        // Both lie in the sand by day, although only one is built like a ray.
        assertTrue(Species.MARBLED_ELECTRIC_RAY.digs() && Species.ANGELSHARK.digs());
    }

    @Test
    void mulletsAndCoastalHuntersWeighWhatWasPublished()
    {
        assertEquals(0.59274, Species.THICKLIP_GREY_MULLET.massKilograms(38.0), 0.01185);
        assertEquals(0.23301, Species.GOLDEN_GREY_MULLET.massKilograms(30.0), 0.00466);
        assertEquals(7.51749, Species.LEERFISH.massKilograms(90.0), 0.15035);
        assertEquals(4.42588, Species.LITTLE_TUNNY.massKilograms(70.0), 0.08852);
    }

    /** Published weights: the heaviest on record of each species, which none of ours may exceed by much. */
    @Test
    void fishOfFrenchFreshWatersWeighWhatTheyShould()
    {
        assertEquals(0.2, Species.MEDITERRANEAN_BARBEL.massKilograms(27.0), 0.02);
        assertEquals(1.4, Species.ROCK_BASS.massKilograms(43.0), 0.05);
        assertTrue(Species.RHONE_STREBER.massKilograms(22.0) < 0.1);
        assertTrue(Species.EUROPEAN_SMELT.massKilograms(28.0) < 0.178);
        assertTrue(Species.STERLET.massKilograms(125.0) < 16.0);
        assertTrue(Species.EUROPEAN_STURGEON.massKilograms(350.0) < 400.0);
        assertEquals(3.6, Species.BLACK_BULLHEAD.massKilograms(66.0), 1.0E-6);
        assertTrue(Species.NINESPINE_STICKLEBACK.isMale(4.0) && !Species.NINESPINE_STICKLEBACK.isMale(6.0));
        assertTrue(Species.FRESHWATER_BLENNY.isMale(12.0) && !Species.FRESHWATER_BLENNY.isMale(6.0));
    }

    @Test
    void fishOfAtlanticCoastsWeighWhatWasPublished()
    {
        assertEquals(0.03854, Species.CORKWING_WRASSE.massKilograms(15.0), 0.00077);
        assertEquals(0.01801, Species.GOLDSINNY_WRASSE.massKilograms(11.5), 0.00036);
        assertEquals(0.01562, Species.ROCK_COOK.massKilograms(12.0), 0.00031);
        assertEquals(0.20279, Species.POUTING.massKilograms(27.0), 0.00406);
        assertEquals(1.90163, Species.SAITHE.massKilograms(60.0), 0.03803);
        assertEquals(4.68999, Species.LING.massKilograms(95.0), 0.09380);
        assertEquals(0.01372, Species.ROCK_GUNNEL.massKilograms(16.0), 0.00027);
        assertEquals(0.01328, Species.SHANNY.massKilograms(11.0), 0.00027);
        assertEquals(0.01849, Species.LONG_SPINED_SEA_SCORPION.massKilograms(12.0), 0.00037);
    }

    @Test
    void moreFishOfTheMediterraneanWeighWhatWasPublished()
    {
        assertEquals(0.35910, Species.MEDITERRANEAN_PARROTFISH.massKilograms(30.0), 0.00718);
        assertEquals(0.01721, Species.BROWN_COMBER.massKilograms(11.0), 0.00034);
        assertEquals(0.00573, Species.PEACOCK_BLENNY.massKilograms(8.0), 0.00011);
        assertEquals(0.00127, Species.RED_BLACK_TRIPLEFIN.massKilograms(5.8), 0.00003);
        assertEquals(0.01652, Species.BLACK_GOBY.massKilograms(11.5), 0.00033);
        assertEquals(0.00984, Species.LONGSPINE_SNIPEFISH.massKilograms(12.0), 0.00020);
        assertEquals(0.25112, Species.DERBIO.massKilograms(32.0), 0.00502);
        assertEquals(0.11534, Species.ATLANTIC_HORSE_MACKEREL.massKilograms(25.0), 0.00231);
        assertEquals(0.68574, Species.SHI_DRUM.massKilograms(40.0), 0.01371);
        assertEquals(0.02629, Species.RED_BANDFISH.massKilograms(38.0), 0.00053);
    }

    @Test
    void sharksAndRaysOfFrenchCoastsWeighWhatWasPublished()
    {
        assertEquals(4.97972, Species.NURSEHOUND.massKilograms(105.0), 0.09959);
        assertEquals(2.69665, Species.STARRY_SMOOTH_HOUND.massKilograms(95.0), 0.05393);
        assertEquals(13.89395, Species.TOPE_SHARK.massKilograms(145.0), 0.27788);
        assertEquals(81.20573, Species.BLUNTNOSE_SIXGILL_SHARK.massKilograms(300.0), 1.62411);
        assertEquals(113.83378, Species.PORBEAGLE.massKilograms(210.0), 2.27668);
        assertEquals(129.65734, Species.SMOOTH_HAMMERHEAD.massKilograms(270.0), 2.59315);
        assertEquals(2.81527, Species.UNDULATE_RAY.massKilograms(48.0), 0.05631);
        assertEquals(13.96424, Species.SPINY_BUTTERFLY_RAY.massKilograms(120.0), 0.27928);
    }

    /** Published weights at published lengths, and what these animals do. */
    @Test
    void crustaceansAndOctopusesOfFrenchCoasts()
    {
        // Adriatic: W = 0.0076 * CL^2.5086 in g and mm. The shell is 0.77 as long as wide.
        for (double width : new double[]{4.0, 6.5, 8.0})
            assertEquals(0.0076 * Math.pow(7.7 * width, 2.5086) / 1000.0, Species.WARTY_CRAB.massKilograms(width), 0.003);
        assertEquals(0.022, Species.SPOT_TAIL_MANTIS_SHRIMP.massKilograms(12.8), 0.001);
        assertEquals(1.414, Species.MUSKY_OCTOPUS.massKilograms(74.0), 0.03);
        assertEquals(2.0, Species.ATLANTIC_WHITE_SPOTTED_OCTOPUS.massKilograms(150.0), 0.04);
        assertTrue(Species.SPINY_SPIDER_CRAB.isMale(14.0) && !Species.SPINY_SPIDER_CRAB.isMale(10.0));
        assertTrue(Species.VELVET_CRAB.defence() == Defence.WARNS && Species.SPOT_TAIL_MANTIS_SHRIMP.body().digs());
        assertTrue(Species.GREAT_RED_HERMIT_CRAB.body().withdraws() && Species.SPINY_SQUAT_LOBSTER.body().fleesBackwards());
    }

    @Test
    void fishOfIndoPacificReefsWeighWhatWasPublished()
    {
        assertEquals(0.10578, Species.CONVICT_SURGEONFISH.massKilograms(17.0), 0.00212);
        assertEquals(0.06541, Species.MOON_WRASSE.massKilograms(18.0), 0.00131);
        assertEquals(0.00560, Species.HUMBUG_DAMSELFISH.massKilograms(6.5), 0.00011);
        assertEquals(0.62632, Species.REDBELLY_YELLOWTAIL_FUSILIER.massKilograms(33.0), 0.01253);
        assertEquals(3.18697, Species.BIGEYE_TREVALLY.massKilograms(60.0), 0.06374);
        assertEquals(3.45150, Species.TITAN_TRIGGERFISH.massKilograms(50.0), 0.06903);
        assertEquals(72.72534, Species.SCALLOPED_HAMMERHEAD.massKilograms(230.0), 1.45451);
        assertEquals(67.46072, Species.SILKY_SHARK.massKilograms(210.0), 1.34921);
    }

    @Test
    void fishOfTheAmazonWeighWhatWasPublished()
    {
        assertEquals(1.38640, Species.SPECKLED_PEACOCK_BASS.massKilograms(45.0), 0.02773);
        assertEquals(27.99241, Species.PIRAIBA.massKilograms(120.0), 0.55985);
        assertEquals(0.04114, Species.BLACK_GHOST_KNIFEFISH.massKilograms(22.0), 0.00082);
        assertEquals(0.00080, Species.RUMMY_NOSE_TETRA.massKilograms(4.0), 0.00002);
        assertEquals(0.11146, Species.SILVER_DOLLAR.massKilograms(14.0), 0.00223);
    }

    @Test
    void fishOfGreatShoalsWeighWhatWasPublished()
    {
        assertEquals(0.01218, Species.EUROPEAN_SPRAT.massKilograms(12.0), 0.00024);
        assertEquals(0.09588, Species.BLUE_WHITING.massKilograms(25.0), 0.00192);
        assertEquals(0.00217, Species.BAY_ANCHOVY.massKilograms(6.5), 0.00004);
        assertEquals(0.00862, Species.JAPANESE_ANCHOVY.massKilograms(12.0), 0.00017);
        assertEquals(0.23716, Species.CHUB_MACKEREL.massKilograms(30.0), 0.00474);
        assertEquals(0.15041, Species.INDIAN_MACKEREL.massKilograms(24.0), 0.00301);
        assertEquals(0.04300, Species.INDIAN_OIL_SARDINE.massKilograms(18.0), 0.00086);
        assertEquals(0.00121, Species.SILVER_CYPRINID.massKilograms(5.5), 0.00002);
    }

    @Test
    void crabsOfTheIndoPacificWeighWhatWasPublished()
    {
        // From Java: 21 to 338 g for widths of 6 to 16 cm.
        assertEquals(0.021, Species.FLOWER_CRAB.massKilograms(6.0), 0.003);
        assertEquals(0.338, Species.FLOWER_CRAB.massKilograms(16.0), 0.015);
    }

    @Test
    void fishOfSouthernAsiaWeighWhatWasPublished()
    {
        assertEquals(0.77014, Species.STRIPED_SNAKEHEAD.massKilograms(45.0), 0.01540);
        assertEquals(0.03836, Species.CLIMBING_PERCH.massKilograms(12.5), 0.00077);
        assertEquals(0.14222, Species.WALKING_CATFISH.massKilograms(26.3), 0.00284);
        assertEquals(1.03576, Species.ASIAN_AROWANA.massKilograms(55.0), 0.02072);
        assertEquals(1.29238, Species.CLOWN_FEATHERBACK.massKilograms(60.0), 0.02585);
        assertEquals(13.48941, Species.GIANT_BARB.massKilograms(100.0), 0.26979);
        assertEquals(2.08207, Species.IRIDESCENT_SHARK.massKilograms(65.0), 0.04164);
        assertEquals(0.00303, Species.KUHLI_LOACH.massKilograms(8.0), 0.00006);
        assertEquals(0.57327, Species.HILSA_SHAD.massKilograms(38.0), 0.01147);
        assertTrue(Species.GIANT_RIVER_PRAWN.isMale(25.0) && !Species.GIANT_RIVER_PRAWN.isMale(18.0));
    }

    @Test
    void fishOfEastAsiaWeighWhatWasPublished()
    {
        assertEquals(3.17807, Species.BIGHEAD_CARP.massKilograms(60.0), 0.06356);
        assertEquals(8.16173, Species.BLACK_CARP.massKilograms(85.0), 0.16323);
        assertEquals(0.94111, Species.NORTHERN_SNAKEHEAD.massKilograms(50.0), 0.01882);
        assertEquals(0.01801, Species.PALE_CHUB.massKilograms(12.0), 0.00036);
        // Lake Dabie, Poland: W = 0.0045 * CW^2.45 in g and mm.
        assertEquals(0.0045 * Math.pow(70.0, 2.45) / 1000.0, Species.CHINESE_MITTEN_CRAB.massKilograms(7.0), 0.003);
        assertTrue(Species.PALE_CHUB.isMale(15.0) && !Species.PALE_CHUB.isMale(12.0));
    }

    @Test
    void fishOfEastAfricanLakesWeighWhatWasPublished()
    {
        assertEquals(0.01950, Species.DUBOISI_CICHLID.massKilograms(10.0), 0.00039);
        assertEquals(0.06901, Species.LIVINGSTONES_CICHLID.massKilograms(17.0), 0.00138);
        assertEquals(0.00389, Species.GOLDEN_JULIE.massKilograms(6.5), 0.00008);
        assertEquals(0.00597, Species.RED_ZEBRA_CICHLID.massKilograms(7.5), 0.00012);
        assertEquals(0.03862, Species.FEATHERFIN_CICHLID.massKilograms(14.0), 0.00077);
        assertEquals(1.98350, Species.SEMUTUNDU.massKilograms(62.0), 0.03967);
        assertEquals(0.00942, Species.LAKE_TANGANYIKA_SARDINE.massKilograms(11.0), 0.00019);
    }

    @Test
    void fishOfCentralAmericaWeighWhatWasPublished()
    {
        assertEquals(0.00671, Species.BANDED_TETRA.massKilograms(7.5), 0.00013);
        assertEquals(0.00385, Species.GREEN_SWORDTAIL.massKilograms(7.0), 0.00008);
        assertEquals(0.04724, Species.PACIFIC_FOUR_EYED_FISH.massKilograms(18.0), 0.00094);
        assertEquals(0.02399, Species.FIREMOUTH_CICHLID.massKilograms(10.0), 0.00048);
        assertEquals(0.01206, Species.CONVICT_CICHLID.massKilograms(7.5), 0.00024);
        assertEquals(0.17122, Species.MIDAS_CICHLID.massKilograms(18.0), 0.00342);
        assertEquals(0.54171, Species.JAGUAR_CICHLID.massKilograms(28.0), 0.01083);
        assertEquals(2.19422, Species.TROPICAL_GAR.massKilograms(75.0), 0.04388);
        assertEquals(0.35928, Species.MACHACA.massKilograms(32.0), 0.00719);
        assertEquals(0.00169, Species.MEXICAN_BLIND_BROTULA.massKilograms(7.0), 0.00003);
        assertEquals(0.09854, Species.CUBAN_CICHLID.massKilograms(15.0), 0.00197);
        assertEquals(0.00416, Species.SIRAJO_GOBY.massKilograms(7.0), 0.00008);
        assertEquals(0.00058, Species.SOUTHERN_PLATYFISH.massKilograms(3.6), 0.00001);
        assertEquals(1.86889, Species.WOLF_CICHLID.massKilograms(38.0), 0.03738);
        assertEquals(4.66416, Species.CUBAN_GAR.massKilograms(95.0), 0.09328);
        assertEquals(0.04429, Species.FILESPINE_CHULIN.massKilograms(16.0), 0.00089);
        // The largest on record: a shell of 60 cm and 22 kg.
        assertEquals(22.0, Species.CENTRAL_AMERICAN_RIVER_TURTLE.massKilograms(60.0), 0.5);
        assertTrue(Species.GREEN_SWORDTAIL.isMale(6.0) && !Species.GREEN_SWORDTAIL.isMale(9.0));
        assertTrue(Species.SOUTHERN_PLATYFISH.isMale(3.0) && !Species.SOUTHERN_PLATYFISH.isMale(4.5));
        assertTrue(Species.WOLF_CICHLID.isMale(50.0) && !Species.WOLF_CICHLID.isMale(35.0));
    }

    @Test
    void animalsOfSouthernSouthAmericaWeighWhatWasPublished()
    {
        assertEquals(1.13431, Species.CORVINA_DRUM.massKilograms(50.0), 0.02269);
        assertEquals(0.61484, Species.ARGENTINE_HAKE.massKilograms(45.0), 0.01230);
        assertEquals(0.00806, Species.FUEGIAN_SPRAT.massKilograms(13.0), 0.00016);
        assertEquals(2.15941, Species.PLOWNOSE_CHIMAERA.massKilograms(65.0), 0.04319);
        assertEquals(0.03126, Species.CHILEAN_CLINGFISH.massKilograms(15.0), 0.00063);
        assertEquals(2.83855, Species.RED_CUSK_EEL.massKilograms(80.0), 0.05677);
        assertEquals(0.51849, Species.PATAGONIAN_BLENNIE.massKilograms(35.0), 0.01037);
        assertEquals(0.77756, Species.REDSPOTTED_CATSHARK.massKilograms(50.0), 0.01555);
        // A female of 136 cm weighed 23 kg, the largest king crabs 8 kg at 19 cm.
        assertEquals(23.0, Species.COMMERSONS_DOLPHIN.massKilograms(136.0), 0.5);
        assertEquals(4.0, Species.SOUTHERN_KING_CRAB.massKilograms(19.0), 0.5);
    }

    @Test
    void animalsOfSoutheastAsianLakesAndRiversWeighWhatWasPublished()
    {
        assertEquals(0.00121, Species.GLASS_CATFISH.massKilograms(6.0), 0.00002);
        assertEquals(0.01072, Species.RED_TAILED_BLACK_SHARK.massKilograms(10.0), 0.00021);
        assertEquals(0.35190, Species.FIRE_EEL.massKilograms(55.0), 0.00704);
        assertEquals(0.00096, Species.RETICULATED_HILLSTREAM_LOACH.massKilograms(5.0), 0.00002);
        assertEquals(0.00025, Species.WATERFALL_CLIMBING_CAVE_FISH.massKilograms(3.2), 0.00001);
        assertEquals(0.00016, Species.SAWBWA_BARB.massKilograms(2.4), 0.00001);
        assertEquals(0.00795, Species.FRESHWATER_SARDINELLA.massKilograms(10.0), 0.00016);
        assertEquals(0.42260, Species.SIAMESE_TIGERFISH.massKilograms(28.0), 0.00845);
        assertEquals(0.10083, Species.KISSING_GOURAMI.massKilograms(17.0), 0.00202);
        assertEquals(0.11498, Species.TINFOIL_BARB.massKilograms(22.0), 0.00230);
    }

    @Test
    void animalsOfTheIndianOceanWeighWhatWasPublished()
    {
        assertEquals(0.00610, Species.MALDIVE_ANEMONEFISH.massKilograms(7.5), 0.00012);
        assertEquals(0.26801, Species.YELLOWBACK_FUSILIER.massKilograms(26.0), 0.00536);
        assertEquals(0.40804, Species.QUEEN_CORIS.massKilograms(32.0), 0.00816);
        assertEquals(0.44541, Species.PUFFADDER_SHYSHARK.massKilograms(45.0), 0.00891);
        assertEquals(0.48006, Species.ROMAN_SEABREAM.massKilograms(30.0), 0.00960);
        assertEquals(7.76672, Species.RED_STEENBRAS.massKilograms(75.0), 0.15533);
        assertEquals(0.07129, Species.GEM_TANG.massKilograms(15.0), 0.00143);
        assertEquals(1.38262, Species.SHORT_TAIL_NURSE_SHARK.massKilograms(62.0), 0.02765);
        assertEquals(0.00153, Species.KNYSNA_SEAHORSE.massKilograms(7.0), 0.00003);
        assertEquals(3.79089, Species.PYJAMA_SHARK.massKilograms(80.0), 0.07582);
        // Adults of 2 to 2.8 m weigh 150 to 200 kg, the heaviest up to 280.
        assertEquals(184.0, Species.INDIAN_OCEAN_HUMPBACK_DOLPHIN.massKilograms(250.0), 4.0);
        assertTrue(Species.QUEEN_CORIS.isMale(45.0) && !Species.QUEEN_CORIS.isMale(30.0));
    }
}
