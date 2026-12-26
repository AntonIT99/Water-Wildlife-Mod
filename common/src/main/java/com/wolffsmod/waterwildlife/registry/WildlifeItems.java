package com.wolffsmod.waterwildlife.registry;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.aquarium.CubeEntity;
import com.wolffsmod.waterwildlife.biology.BodyPlan;
import com.wolffsmod.waterwildlife.biology.ColourVariant;
import com.wolffsmod.waterwildlife.biology.Species;
import com.wolffsmod.waterwildlife.diving.DivingFinsItem;
import com.wolffsmod.waterwildlife.diving.DivingMaskItem;
import com.wolffsmod.waterwildlife.diving.DivingTankItem;
import com.wolffsmod.waterwildlife.diving.HandPumpItem;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.item.FieldGuideItem;
import com.wolffsmod.waterwildlife.item.FishStacks;
import com.wolffsmod.waterwildlife.platform.ItemRegistry;
import org.jetbrains.annotations.Nullable;

import net.minecraft.ChatFormatting;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.core.registries.Registries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.chat.Component;
import net.minecraft.tags.TagKey;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.food.Foods;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.block.DispenserBlock;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import java.util.stream.Stream;

public final class WildlifeItems
{
    public static final Supplier<Item> EUROPEAN_PERCH_SPAWN_EGG = ItemRegistry.spawnEgg("european_perch_spawn_egg", WildlifeEntities.EUROPEAN_PERCH, Species.EUROPEAN_PERCH.scientificName(), 0x7D8440,
        0xDE5A2A);

    public static final Supplier<Item> SADDLED_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("saddled_seabream_spawn_egg", WildlifeEntities.SADDLED_SEABREAM, Species.SADDLED_SEABREAM.scientificName(),
        0xAEB9C4, 0x16181C);

    public static final Supplier<Item> TWO_BANDED_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("two_banded_seabream_spawn_egg", WildlifeEntities.TWO_BANDED_SEABREAM,
        Species.TWO_BANDED_SEABREAM.scientificName(), 0xB9B08A, 0x1B1A20);

    public static final Supplier<Item> NORTHERN_PIKE_SPAWN_EGG = ItemRegistry.spawnEgg("northern_pike_spawn_egg", WildlifeEntities.NORTHERN_PIKE, Species.NORTHERN_PIKE.scientificName(), 0x565F2E,
        0xE2D690);

    public static final Supplier<Item> COMMON_ROACH_SPAWN_EGG = ItemRegistry.spawnEgg("common_roach_spawn_egg", WildlifeEntities.COMMON_ROACH, Species.COMMON_ROACH.scientificName(), 0xB4BDBE,
        0xC8442A);

    public static final Supplier<Item> MEDITERRANEAN_DAMSELFISH_SPAWN_EGG = ItemRegistry.spawnEgg("mediterranean_damselfish_spawn_egg", WildlifeEntities.MEDITERRANEAN_DAMSELFISH,
        Species.MEDITERRANEAN_DAMSELFISH.scientificName(), 0x3A2A22, 0xC9A24A);

    public static final Supplier<Item> MEDITERRANEAN_RAINBOW_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("mediterranean_rainbow_wrasse_spawn_egg", WildlifeEntities.MEDITERRANEAN_RAINBOW_WRASSE,
        Species.MEDITERRANEAN_RAINBOW_WRASSE.scientificName(), 0x2E8F7A, 0xF07A24);

    public static final Supplier<Item> SALEMA_SPAWN_EGG = ItemRegistry.spawnEgg("salema_spawn_egg", WildlifeEntities.SALEMA, Species.SALEMA.scientificName(), 0xAEBBC2, 0xE0A32E);

    public static final Supplier<Item> DUSKY_GROUPER_SPAWN_EGG = ItemRegistry.spawnEgg("dusky_grouper_spawn_egg", WildlifeEntities.DUSKY_GROUPER, Species.DUSKY_GROUPER.scientificName(), 0x4A3023,
        0xD8C98A);

    public static final Supplier<Item> YELLOWMOUTH_BARRACUDA_SPAWN_EGG = ItemRegistry.spawnEgg("yellowmouth_barracuda_spawn_egg", WildlifeEntities.YELLOWMOUTH_BARRACUDA,
        Species.YELLOWMOUTH_BARRACUDA.scientificName(), 0x93A4AC, 0xE2C23C);

    public static final Supplier<Item> RED_SCORPIONFISH_SPAWN_EGG = ItemRegistry.spawnEgg("red_scorpionfish_spawn_egg", WildlifeEntities.RED_SCORPIONFISH, Species.RED_SCORPIONFISH.scientificName(),
        0xB4452F, 0xEBC4A4);

    public static final Supplier<Item> MEDITERRANEAN_MORAY_SPAWN_EGG = ItemRegistry.spawnEgg("mediterranean_moray_spawn_egg", WildlifeEntities.MEDITERRANEAN_MORAY,
        Species.MEDITERRANEAN_MORAY.scientificName(), 0x3A2A20, 0xE0B848);

    public static final Supplier<Item> COMMON_OCTOPUS_SPAWN_EGG = ItemRegistry.spawnEgg("common_octopus_spawn_egg", WildlifeEntities.COMMON_OCTOPUS, Species.COMMON_OCTOPUS.scientificName(), 0x9A5A3C,
        0xE6D3B8);

    public static final Supplier<Item> ORNATE_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("ornate_wrasse_spawn_egg", WildlifeEntities.ORNATE_WRASSE, Species.ORNATE_WRASSE.scientificName(), 0x5E9A3C,
        0x2E6FC0);

    public static final Supplier<Item> PAINTED_COMBER_SPAWN_EGG = ItemRegistry.spawnEgg("painted_comber_spawn_egg", WildlifeEntities.PAINTED_COMBER, Species.PAINTED_COMBER.scientificName(), 0xB98A6A,
        0x5A86D8);

    public static final Supplier<Item> STRIPED_RED_MULLET_SPAWN_EGG = ItemRegistry.spawnEgg("striped_red_mullet_spawn_egg", WildlifeEntities.STRIPED_RED_MULLET,
        Species.STRIPED_RED_MULLET.scientificName(), 0xC8543C, 0xEBC94E);

    public static final Supplier<Item> SWALLOWTAIL_SEAPERCH_SPAWN_EGG = ItemRegistry.spawnEgg("swallowtail_seaperch_spawn_egg", WildlifeEntities.SWALLOWTAIL_SEAPERCH,
        Species.SWALLOWTAIL_SEAPERCH.scientificName(), 0xE86A7C, 0xF2CF4A);

    public static final Supplier<Item> OCELLARIS_CLOWNFISH_SPAWN_EGG = ItemRegistry.spawnEgg("ocellaris_clownfish_spawn_egg", WildlifeEntities.OCELLARIS_CLOWNFISH,
        Species.OCELLARIS_CLOWNFISH.scientificName(), 0xF07A1E, 0xF4F2EA);

    public static final Supplier<Item> REGAL_BLUE_TANG_SPAWN_EGG = ItemRegistry.spawnEgg("regal_blue_tang_spawn_egg", WildlifeEntities.REGAL_BLUE_TANG, Species.REGAL_BLUE_TANG.scientificName(),
        0x1F4FD8, 0xF7D21E);

    public static final Supplier<Item> MOORISH_IDOL_SPAWN_EGG = ItemRegistry.spawnEgg("moorish_idol_spawn_egg", WildlifeEntities.MOORISH_IDOL, Species.MOORISH_IDOL.scientificName(), 0xF6E27A,
        0x15151A);

    public static final Supplier<Item> EMPEROR_ANGELFISH_SPAWN_EGG = ItemRegistry.spawnEgg("emperor_angelfish_spawn_egg", WildlifeEntities.EMPEROR_ANGELFISH,
        Species.EMPEROR_ANGELFISH.scientificName(), 0x2A3FA0, 0xF5C832);

    public static final Supplier<Item> BULLETHEAD_PARROTFISH_SPAWN_EGG = ItemRegistry.spawnEgg("bullethead_parrotfish_spawn_egg", WildlifeEntities.BULLETHEAD_PARROTFISH,
        Species.BULLETHEAD_PARROTFISH.scientificName(), 0x3FA79A, 0xE58A6B);

    public static final Supplier<Item> RED_LIONFISH_SPAWN_EGG = ItemRegistry.spawnEgg("red_lionfish_spawn_egg", WildlifeEntities.RED_LIONFISH, Species.RED_LIONFISH.scientificName(), 0x9C2F22,
        0xF1E3D3);

    public static final Supplier<Item> LARGEMOUTH_BASS_SPAWN_EGG = ItemRegistry.spawnEgg("largemouth_bass_spawn_egg", WildlifeEntities.LARGEMOUTH_BASS, Species.LARGEMOUTH_BASS.scientificName(),
        0x6B7A3A, 0x23281A);

    public static final Supplier<Item> PUMPKINSEED_SPAWN_EGG = ItemRegistry.spawnEgg("pumpkinseed_spawn_egg", WildlifeEntities.PUMPKINSEED, Species.PUMPKINSEED.scientificName(), 0xC98A2E, 0x2FA3A8);

    public static final Supplier<Item> CHANNEL_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("channel_catfish_spawn_egg", WildlifeEntities.CHANNEL_CATFISH, Species.CHANNEL_CATFISH.scientificName(),
        0x6F7B80, 0xD9D6C6);

    public static final Supplier<Item> RAINBOW_TROUT_SPAWN_EGG = ItemRegistry.spawnEgg("rainbow_trout_spawn_egg", WildlifeEntities.RAINBOW_TROUT, Species.RAINBOW_TROUT.scientificName(), 0x7C8A54,
        0xD9667E);

    public static final Supplier<Item> LONGNOSE_GAR_SPAWN_EGG = ItemRegistry.spawnEgg("longnose_gar_spawn_egg", WildlifeEntities.LONGNOSE_GAR, Species.LONGNOSE_GAR.scientificName(), 0x7A7A4C,
        0x1F1D16);

    public static final Supplier<Item> GOLDEN_SHINER_SPAWN_EGG = ItemRegistry.spawnEgg("golden_shiner_spawn_egg", WildlifeEntities.GOLDEN_SHINER, Species.GOLDEN_SHINER.scientificName(), 0xC9A537,
        0x4A4A22);

    public static final Supplier<Item> NEON_TETRA_SPAWN_EGG = ItemRegistry.spawnEgg("neon_tetra_spawn_egg", WildlifeEntities.NEON_TETRA, Species.NEON_TETRA.scientificName(), 0x2FC4E8, 0xD8242C);

    public static final Supplier<Item> FRESHWATER_ANGELFISH_SPAWN_EGG = ItemRegistry.spawnEgg("freshwater_angelfish_spawn_egg", WildlifeEntities.FRESHWATER_ANGELFISH,
        Species.FRESHWATER_ANGELFISH.scientificName(), 0xC9CCBE, 0x23221F);

    public static final Supplier<Item> RED_BELLIED_PIRANHA_SPAWN_EGG = ItemRegistry.spawnEgg("red_bellied_piranha_spawn_egg", WildlifeEntities.RED_BELLIED_PIRANHA,
        Species.RED_BELLIED_PIRANHA.scientificName(), 0x6F7C80, 0xD0432A);

    public static final Supplier<Item> TAMBAQUI_SPAWN_EGG = ItemRegistry.spawnEgg("tambaqui_spawn_egg", WildlifeEntities.TAMBAQUI, Species.TAMBAQUI.scientificName(), 0x7A7440, 0x1C1C1A);

    public static final Supplier<Item> REDTAIL_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("redtail_catfish_spawn_egg", WildlifeEntities.REDTAIL_CATFISH, Species.REDTAIL_CATFISH.scientificName(),
        0x3B3A36, 0xD9481F);

    public static final Supplier<Item> ARAPAIMA_SPAWN_EGG = ItemRegistry.spawnEgg("arapaima_spawn_egg", WildlifeEntities.ARAPAIMA, Species.ARAPAIMA.scientificName(), 0x5E6A55, 0xB3322B);

    public static final Supplier<Item> ATLANTIC_MACKEREL_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_mackerel_spawn_egg", WildlifeEntities.ATLANTIC_MACKEREL,
        Species.ATLANTIC_MACKEREL.scientificName(), 0x2F6F8F, 0x10202E);

    public static final Supplier<Item> ATLANTIC_HERRING_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_herring_spawn_egg", WildlifeEntities.ATLANTIC_HERRING, Species.ATLANTIC_HERRING.scientificName(),
        0x9FB4C4, 0x24506E);

    public static final Supplier<Item> HADDOCK_SPAWN_EGG = ItemRegistry.spawnEgg("haddock_spawn_egg", WildlifeEntities.HADDOCK, Species.HADDOCK.scientificName(), 0x8C8794, 0x26222B);

    public static final Supplier<Item> CUCKOO_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("cuckoo_wrasse_spawn_egg", WildlifeEntities.CUCKOO_WRASSE, Species.CUCKOO_WRASSE.scientificName(), 0xE8785A,
        0x2A5FD0);

    public static final Supplier<Item> EUROPEAN_SEABASS_SPAWN_EGG = ItemRegistry.spawnEgg("european_seabass_spawn_egg", WildlifeEntities.EUROPEAN_SEABASS, Species.EUROPEAN_SEABASS.scientificName(),
        0xA9B4BA, 0x4A5A62);

    public static final Supplier<Item> POLLACK_SPAWN_EGG = ItemRegistry.spawnEgg("pollack_spawn_egg", WildlifeEntities.POLLACK, Species.POLLACK.scientificName(), 0x6E6A3C, 0xC9B277);

    public static final Supplier<Item> SEA_GOLDIE_SPAWN_EGG = ItemRegistry.spawnEgg("sea_goldie_spawn_egg", WildlifeEntities.SEA_GOLDIE, Species.SEA_GOLDIE.scientificName(), 0xF58A2C, 0xC04A9A);

    public static final Supplier<Item> POWDER_BLUE_TANG_SPAWN_EGG = ItemRegistry.spawnEgg("powder_blue_tang_spawn_egg", WildlifeEntities.POWDER_BLUE_TANG, Species.POWDER_BLUE_TANG.scientificName(),
        0x5FA8E8, 0xF5D03A);

    public static final Supplier<Item> COMMON_BLUESTRIPE_SNAPPER_SPAWN_EGG = ItemRegistry.spawnEgg("common_bluestripe_snapper_spawn_egg", WildlifeEntities.COMMON_BLUESTRIPE_SNAPPER,
        Species.COMMON_BLUESTRIPE_SNAPPER.scientificName(), 0xF2CC30, 0x4FA3E0);

    public static final Supplier<Item> ORIENTAL_SWEETLIPS_SPAWN_EGG = ItemRegistry.spawnEgg("oriental_sweetlips_spawn_egg", WildlifeEntities.ORIENTAL_SWEETLIPS,
        Species.ORIENTAL_SWEETLIPS.scientificName(), 0xF2EFE2, 0x1F1D22);

    public static final Supplier<Item> CORAL_HIND_SPAWN_EGG = ItemRegistry.spawnEgg("coral_hind_spawn_egg", WildlifeEntities.CORAL_HIND, Species.CORAL_HIND.scientificName(), 0xE8481E, 0x7FC4F0);

    public static final Supplier<Item> DASH_AND_DOT_GOATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("dash_and_dot_goatfish_spawn_egg", WildlifeEntities.DASH_AND_DOT_GOATFISH,
        Species.DASH_AND_DOT_GOATFISH.scientificName(), 0xEDE6D2, 0x2A2220);

    public static final Supplier<Item> GARIBALDI_SPAWN_EGG = ItemRegistry.spawnEgg("garibaldi_spawn_egg", WildlifeEntities.GARIBALDI, Species.GARIBALDI.scientificName(), 0xFF7A14, 0xFFB04A);

    public static final Supplier<Item> CALIFORNIA_SHEEPHEAD_SPAWN_EGG = ItemRegistry.spawnEgg("california_sheephead_spawn_egg", WildlifeEntities.CALIFORNIA_SHEEPHEAD,
        Species.CALIFORNIA_SHEEPHEAD.scientificName(), 0xC9645A, 0x201C20);

    public static final Supplier<Item> COPPER_ROCKFISH_SPAWN_EGG = ItemRegistry.spawnEgg("copper_rockfish_spawn_egg", WildlifeEntities.COPPER_ROCKFISH, Species.COPPER_ROCKFISH.scientificName(),
        0xB5672E, 0xF0DCC8);

    public static final Supplier<Item> LINGCOD_SPAWN_EGG = ItemRegistry.spawnEgg("lingcod_spawn_egg", WildlifeEntities.LINGCOD, Species.LINGCOD.scientificName(), 0x6B5B3E, 0xB08A4A);

    public static final Supplier<Item> YELLOWFIN_TUNA_SPAWN_EGG = ItemRegistry.spawnEgg("yellowfin_tuna_spawn_egg", WildlifeEntities.YELLOWFIN_TUNA, Species.YELLOWFIN_TUNA.scientificName(), 0x1F3F6E,
        0xF2D22E);

    public static final Supplier<Item> AYU_SPAWN_EGG = ItemRegistry.spawnEgg("ayu_spawn_egg", WildlifeEntities.AYU, Species.AYU.scientificName(), 0x7C7A4E, 0xF0C828);

    public static final Supplier<Item> POND_LOACH_SPAWN_EGG = ItemRegistry.spawnEgg("pond_loach_spawn_egg", WildlifeEntities.POND_LOACH, Species.POND_LOACH.scientificName(), 0x9A7B45, 0x3A2C1A);

    public static final Supplier<Item> AMUR_CARP_SPAWN_EGG = ItemRegistry.spawnEgg("amur_carp_spawn_egg", WildlifeEntities.AMUR_CARP, Species.AMUR_CARP.scientificName(), 0xA39A72, 0xC8552E);

    public static final Supplier<Item> CHINESE_PERCH_SPAWN_EGG = ItemRegistry.spawnEgg("chinese_perch_spawn_egg", WildlifeEntities.CHINESE_PERCH, Species.CHINESE_PERCH.scientificName(), 0xA89A48,
        0x40301A);

    public static final Supplier<Item> ZEBRAFISH_SPAWN_EGG = ItemRegistry.spawnEgg("zebrafish_spawn_egg", WildlifeEntities.ZEBRAFISH, Species.ZEBRAFISH.scientificName(), 0x2C4A78, 0xE8C860);

    public static final Supplier<Item> GOLDEN_MAHSEER_SPAWN_EGG = ItemRegistry.spawnEgg("golden_mahseer_spawn_egg", WildlifeEntities.GOLDEN_MAHSEER, Species.GOLDEN_MAHSEER.scientificName(), 0xB08C3C,
        0xE8B040);

    public static final Supplier<Item> BROWN_TROUT_SPAWN_EGG = ItemRegistry.spawnEgg("brown_trout_spawn_egg", WildlifeEntities.BROWN_TROUT, Species.BROWN_TROUT.scientificName(), 0x8A6B32, 0xB03A22);

    public static final Supplier<Item> GUDGEON_SPAWN_EGG = ItemRegistry.spawnEgg("gudgeon_spawn_egg", WildlifeEntities.GUDGEON, Species.GUDGEON.scientificName(), 0x9A8557, 0x36405A);

    public static final Supplier<Item> TENCH_SPAWN_EGG = ItemRegistry.spawnEgg("tench_spawn_egg", WildlifeEntities.TENCH, Species.TENCH.scientificName(), 0x6B6A2C, 0xB8792E);

    public static final Supplier<Item> COMMON_BREAM_SPAWN_EGG = ItemRegistry.spawnEgg("common_bream_spawn_egg", WildlifeEntities.COMMON_BREAM, Species.COMMON_BREAM.scientificName(), 0x9C8D66,
        0x3E3A36);

    public static final Supplier<Item> ZANDER_SPAWN_EGG = ItemRegistry.spawnEgg("zander_spawn_egg", WildlifeEntities.ZANDER, Species.ZANDER.scientificName(), 0x8C8F6A, 0x4A4D38);

    public static final Supplier<Item> WELS_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("wels_catfish_spawn_egg", WildlifeEntities.WELS_CATFISH, Species.WELS_CATFISH.scientificName(), 0x3F4238,
        0xB9AE8A);

    public static final Supplier<Item> NILE_TILAPIA_SPAWN_EGG = ItemRegistry.spawnEgg("nile_tilapia_spawn_egg", WildlifeEntities.NILE_TILAPIA, Species.NILE_TILAPIA.scientificName(), 0x8A8A6E,
        0xB5655E);

    public static final Supplier<Item> AFRICAN_TIGERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("african_tigerfish_spawn_egg", WildlifeEntities.AFRICAN_TIGERFISH,
        Species.AFRICAN_TIGERFISH.scientificName(), 0xC9D0CE, 0xE8641E);

    public static final Supplier<Item> NILE_PERCH_SPAWN_EGG = ItemRegistry.spawnEgg("nile_perch_spawn_egg", WildlifeEntities.NILE_PERCH, Species.NILE_PERCH.scientificName(), 0x8E958F, 0x2F3431);

    public static final Supplier<Item> AFRICAN_SHARPTOOTH_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("african_sharptooth_catfish_spawn_egg", WildlifeEntities.AFRICAN_SHARPTOOTH_CATFISH,
        Species.AFRICAN_SHARPTOOTH_CATFISH.scientificName(), 0x4A4C44, 0xD8D0BC);

    public static final Supplier<Item> AFRICAN_JEWELFISH_SPAWN_EGG = ItemRegistry.spawnEgg("african_jewelfish_spawn_egg", WildlifeEntities.AFRICAN_JEWELFISH,
        Species.AFRICAN_JEWELFISH.scientificName(), 0xA52A1E, 0x3FD0C9);

    public static final Supplier<Item> ELEPHANTNOSE_FISH_SPAWN_EGG = ItemRegistry.spawnEgg("elephantnose_fish_spawn_egg", WildlifeEntities.ELEPHANTNOSE_FISH,
        Species.ELEPHANTNOSE_FISH.scientificName(), 0x33292B, 0xE9E2D2);

    public static final Supplier<Item> RED_SEA_CLOWNFISH_SPAWN_EGG = ItemRegistry.spawnEgg("red_sea_clownfish_spawn_egg", WildlifeEntities.RED_SEA_CLOWNFISH,
        Species.RED_SEA_CLOWNFISH.scientificName(), 0xF09A1E, 0xF2F5F8);

    public static final Supplier<Item> BLUECHEEK_BUTTERFLYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("bluecheek_butterflyfish_spawn_egg", WildlifeEntities.BLUECHEEK_BUTTERFLYFISH,
        Species.BLUECHEEK_BUTTERFLYFISH.scientificName(), 0xF6C81C, 0x5F7286);

    public static final Supplier<Item> SOHAL_SURGEONFISH_SPAWN_EGG = ItemRegistry.spawnEgg("sohal_surgeonfish_spawn_egg", WildlifeEntities.SOHAL_SURGEONFISH,
        Species.SOHAL_SURGEONFISH.scientificName(), 0xC9CDCB, 0x1B1C22);

    public static final Supplier<Item> RED_SEA_PICASSO_TRIGGERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("red_sea_picasso_triggerfish_spawn_egg", WildlifeEntities.RED_SEA_PICASSO_TRIGGERFISH,
        Species.RED_SEA_PICASSO_TRIGGERFISH.scientificName(), 0xB79A68, 0x24357E);

    public static final Supplier<Item> KLUNZINGERS_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("klunzingers_wrasse_spawn_egg", WildlifeEntities.KLUNZINGERS_WRASSE,
        Species.KLUNZINGERS_WRASSE.scientificName(), 0x5FB070, 0xC8307E);

    public static final Supplier<Item> INDIAN_OCEAN_CROCODILEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("indian_ocean_crocodilefish_spawn_egg", WildlifeEntities.INDIAN_OCEAN_CROCODILEFISH,
        Species.INDIAN_OCEAN_CROCODILEFISH.scientificName(), 0xB9AE97, 0x5A5044);

    public static final Supplier<Item> EUROPEAN_PLAICE_SPAWN_EGG = ItemRegistry.spawnEgg("european_plaice_spawn_egg", WildlifeEntities.EUROPEAN_PLAICE, Species.EUROPEAN_PLAICE.scientificName(),
        0x7A6440, 0xE0702A);

    public static final Supplier<Item> SMALL_SPOTTED_CATSHARK_SPAWN_EGG = ItemRegistry.spawnEgg("small_spotted_catshark_spawn_egg", WildlifeEntities.SMALL_SPOTTED_CATSHARK,
        Species.SMALL_SPOTTED_CATSHARK.scientificName(), 0xB79A74, 0x4A3322);

    public static final Supplier<Item> ATLANTIC_WOLFFISH_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_wolffish_spawn_egg", WildlifeEntities.ATLANTIC_WOLFFISH,
        Species.ATLANTIC_WOLFFISH.scientificName(), 0x6F7C8C, 0x2A3140);

    public static final Supplier<Item> GARFISH_SPAWN_EGG = ItemRegistry.spawnEgg("garfish_spawn_egg", WildlifeEntities.GARFISH, Species.GARFISH.scientificName(), 0x2F6B62, 0xD8E2E6);

    public static final Supplier<Item> LUMPFISH_SPAWN_EGG = ItemRegistry.spawnEgg("lumpfish_spawn_egg", WildlifeEntities.LUMPFISH, Species.LUMPFISH.scientificName(), 0x6E8C90, 0xD9622B);

    public static final Supplier<Item> LESSER_SAND_EEL_SPAWN_EGG = ItemRegistry.spawnEgg("lesser_sand_eel_spawn_egg", WildlifeEntities.LESSER_SAND_EEL, Species.LESSER_SAND_EEL.scientificName(),
        0xB8A878, 0xDCE6EA);

    public static final Supplier<Item> MURRAY_COD_SPAWN_EGG = ItemRegistry.spawnEgg("murray_cod_spawn_egg", WildlifeEntities.MURRAY_COD, Species.MURRAY_COD.scientificName(), 0x7F8A3E, 0x2E3418);

    public static final Supplier<Item> GOLDEN_PERCH_SPAWN_EGG = ItemRegistry.spawnEgg("golden_perch_spawn_egg", WildlifeEntities.GOLDEN_PERCH, Species.GOLDEN_PERCH.scientificName(), 0xB08A2E,
        0x4E5426);

    public static final Supplier<Item> MURRAY_RIVER_RAINBOWFISH_SPAWN_EGG = ItemRegistry.spawnEgg("murray_river_rainbowfish_spawn_egg", WildlifeEntities.MURRAY_RIVER_RAINBOWFISH,
        Species.MURRAY_RIVER_RAINBOWFISH.scientificName(), 0x9AA88C, 0xE08A2A);

    public static final Supplier<Item> AUSTRALIAN_LUNGFISH_SPAWN_EGG = ItemRegistry.spawnEgg("australian_lungfish_spawn_egg", WildlifeEntities.AUSTRALIAN_LUNGFISH,
        Species.AUSTRALIAN_LUNGFISH.scientificName(), 0x5C5A3C, 0xC98F62);

    public static final Supplier<Item> EEL_TAILED_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("eel_tailed_catfish_spawn_egg", WildlifeEntities.EEL_TAILED_CATFISH,
        Species.EEL_TAILED_CATFISH.scientificName(), 0x6B5B40, 0x2C2720);

    public static final Supplier<Item> BARRAMUNDI_SPAWN_EGG = ItemRegistry.spawnEgg("barramundi_spawn_egg", WildlifeEntities.BARRAMUNDI, Species.BARRAMUNDI.scientificName(), 0x8D9A92, 0xC9A24A);

    public static final Supplier<Item> BROOK_TROUT_SPAWN_EGG = ItemRegistry.spawnEgg("brook_trout_spawn_egg", WildlifeEntities.BROOK_TROUT, Species.BROOK_TROUT.scientificName(), 0x55602F, 0xE8762C);

    public static final Supplier<Item> TOPMOUTH_GUDGEON_SPAWN_EGG = ItemRegistry.spawnEgg("topmouth_gudgeon_spawn_egg", WildlifeEntities.TOPMOUTH_GUDGEON, Species.TOPMOUTH_GUDGEON.scientificName(),
        0xB9B48E, 0x3C4350);

    public static final Supplier<Item> LAKE_CONSTANCE_WHITEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("lake_constance_whitefish_spawn_egg", WildlifeEntities.LAKE_CONSTANCE_WHITEFISH,
        Species.LAKE_CONSTANCE_WHITEFISH.scientificName(), 0xC9D3D8, 0x3E5F7A);

    public static final Supplier<Item> EUROPEAN_CHUB_SPAWN_EGG = ItemRegistry.spawnEgg("european_chub_spawn_egg", WildlifeEntities.EUROPEAN_CHUB, Species.EUROPEAN_CHUB.scientificName(), 0x8F8A66,
        0xD9662E);

    public static final Supplier<Item> COMMON_DACE_SPAWN_EGG = ItemRegistry.spawnEgg("common_dace_spawn_egg", WildlifeEntities.COMMON_DACE, Species.COMMON_DACE.scientificName(), 0xB7BDB4, 0xD9A860);

    public static final Supplier<Item> RUFFE_SPAWN_EGG = ItemRegistry.spawnEgg("ruffe_spawn_egg", WildlifeEntities.RUFFE, Species.RUFFE.scientificName(), 0x9A8A4E, 0x3F3A24);

    public static final Supplier<Item> COMMON_RUDD_SPAWN_EGG = ItemRegistry.spawnEgg("common_rudd_spawn_egg", WildlifeEntities.COMMON_RUDD, Species.COMMON_RUDD.scientificName(), 0xA8935A, 0xC8321E);

    public static final Supplier<Item> LAKE_CHAR_SPAWN_EGG = ItemRegistry.spawnEgg("lake_char_spawn_egg", WildlifeEntities.LAKE_CHAR, Species.LAKE_CHAR.scientificName(), 0x4A5748, 0xE2602A);

    /** What kept fish eat when it is thrown into their water. */
    public static final TagKey<Item> PLANT_FISH_FOOD = TagKey.create(Registries.ITEM, WaterWildlife.id("fish_food/plant"));
    public static final TagKey<Item> ANIMAL_FISH_FOOD = TagKey.create(Registries.ITEM, WaterWildlife.id("fish_food/animal"));

    public static final Supplier<Item> HUMPHEAD_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("humphead_wrasse_spawn_egg", WildlifeEntities.HUMPHEAD_WRASSE, Species.HUMPHEAD_WRASSE.scientificName(),
        0x5E8F86, 0x2F4F6A);

    public static final Supplier<Item> GIANT_TREVALLY_SPAWN_EGG = ItemRegistry.spawnEgg("giant_trevally_spawn_egg", WildlifeEntities.GIANT_TREVALLY, Species.GIANT_TREVALLY.scientificName(), 0xAEB9BE,
        0x23282E);

    public static final Supplier<Item> LONGSPINE_PORCUPINEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("longspine_porcupinefish_spawn_egg", WildlifeEntities.LONGSPINE_PORCUPINEFISH,
        Species.LONGSPINE_PORCUPINEFISH.scientificName(), 0xD8C79A, 0x4A3426);

    public static final Supplier<Item> RIBBON_EEL_SPAWN_EGG = ItemRegistry.spawnEgg("ribbon_eel_spawn_egg", WildlifeEntities.RIBBON_EEL, Species.RIBBON_EEL.scientificName(), 0x2257D6, 0xF5D21F);

    public static final Supplier<Item> MAHI_MAHI_SPAWN_EGG = ItemRegistry.spawnEgg("mahi_mahi_spawn_egg", WildlifeEntities.MAHI_MAHI, Species.MAHI_MAHI.scientificName(), 0xE3C62B, 0x1F7FA8);

    public static final Supplier<Item> SPOTTED_GARDEN_EEL_SPAWN_EGG = ItemRegistry.spawnEgg("spotted_garden_eel_spawn_egg", WildlifeEntities.SPOTTED_GARDEN_EEL,
        Species.SPOTTED_GARDEN_EEL.scientificName(), 0xF1EDE0, 0x1E1A18);

    public static final Supplier<Item> GUPPY_SPAWN_EGG = ItemRegistry.spawnEgg("guppy_spawn_egg", WildlifeEntities.GUPPY, Species.GUPPY.scientificName(), 0x8C8A68, 0xE8792B);

    public static final Supplier<Item> BRONZE_CORYDORAS_SPAWN_EGG = ItemRegistry.spawnEgg("bronze_corydoras_spawn_egg", WildlifeEntities.BRONZE_CORYDORAS, Species.BRONZE_CORYDORAS.scientificName(),
        0x7A7347, 0x2F4B45);

    public static final Supplier<Item> BLUE_DISCUS_SPAWN_EGG = ItemRegistry.spawnEgg("blue_discus_spawn_egg", WildlifeEntities.BLUE_DISCUS, Species.BLUE_DISCUS.scientificName(), 0xB07A3A, 0x3E8FA8);

    public static final Supplier<Item> SIAMESE_FIGHTING_FISH_SPAWN_EGG = ItemRegistry.spawnEgg("siamese_fighting_fish_spawn_egg", WildlifeEntities.SIAMESE_FIGHTING_FISH,
        Species.SIAMESE_FIGHTING_FISH.scientificName(), 0x4A1F1C, 0x2FA39A);

    public static final Supplier<Item> TIGER_BARB_SPAWN_EGG = ItemRegistry.spawnEgg("tiger_barb_spawn_egg", WildlifeEntities.TIGER_BARB, Species.TIGER_BARB.scientificName(), 0xD9A850, 0x1E1C1A);

    public static final Supplier<Item> HARLEQUIN_RASBORA_SPAWN_EGG = ItemRegistry.spawnEgg("harlequin_rasbora_spawn_egg", WildlifeEntities.HARLEQUIN_RASBORA,
        Species.HARLEQUIN_RASBORA.scientificName(), 0xD9794A, 0x1F2440);

    public static final Supplier<Item> CLOWN_LOACH_SPAWN_EGG = ItemRegistry.spawnEgg("clown_loach_spawn_egg", WildlifeEntities.CLOWN_LOACH, Species.CLOWN_LOACH.scientificName(), 0xE88A2E, 0x1C1A18);

    public static final Supplier<Item> DWARF_GOURAMI_SPAWN_EGG = ItemRegistry.spawnEgg("dwarf_gourami_spawn_egg", WildlifeEntities.DWARF_GOURAMI, Species.DWARF_GOURAMI.scientificName(), 0xC4452B,
        0x6FC3D6);

    // Before the usual egg: of several for one animal, other mods are given the last.
    public static final Supplier<Item> GOLDEN_GOLDFISH_SPAWN_EGG = variantEgg("goldfish_spawn_egg", "gold", WildlifeEntities.GOLDFISH, Species.GOLDFISH.scientificName(), 0xF47C1C, 0xFFD27A);

    public static final Supplier<Item> GOLDFISH_SPAWN_EGG = ItemRegistry.spawnEgg("goldfish_spawn_egg", WildlifeEntities.GOLDFISH, Species.GOLDFISH.scientificName(), 0x8A7A3C, 0xD8C684);

    public static final Supplier<Item> ANTARCTIC_SILVERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("antarctic_silverfish_spawn_egg", WildlifeEntities.ANTARCTIC_SILVERFISH,
        Species.ANTARCTIC_SILVERFISH.scientificName(), 0xB9AEC4, 0x6E6480);

    public static final Supplier<Item> ANTARCTIC_TOOTHFISH_SPAWN_EGG = ItemRegistry.spawnEgg("antarctic_toothfish_spawn_egg", WildlifeEntities.ANTARCTIC_TOOTHFISH,
        Species.ANTARCTIC_TOOTHFISH.scientificName(), 0x5B4A3F, 0xA79C8E);

    public static final Supplier<Item> BLACKFIN_ICEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("blackfin_icefish_spawn_egg", WildlifeEntities.BLACKFIN_ICEFISH, Species.BLACKFIN_ICEFISH.scientificName(),
        0xCFCFC2, 0x4A4436);

    public static final Supplier<Item> EMERALD_ROCKCOD_SPAWN_EGG = ItemRegistry.spawnEgg("emerald_rockcod_spawn_egg", WildlifeEntities.EMERALD_ROCKCOD, Species.EMERALD_ROCKCOD.scientificName(),
        0x9A7468, 0x4B3440);

    public static final Supplier<Item> POLAR_COD_SPAWN_EGG = ItemRegistry.spawnEgg("polar_cod_spawn_egg", WildlifeEntities.POLAR_COD, Species.POLAR_COD.scientificName(), 0x5D5A55, 0xC9BE9A);

    public static final Supplier<Item> GREENLAND_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("greenland_shark_spawn_egg", WildlifeEntities.GREENLAND_SHARK, Species.GREENLAND_SHARK.scientificName(),
        0x5E5F5E, 0x9AA3A0);

    public static final Supplier<Item> SHORTHORN_SCULPIN_SPAWN_EGG = ItemRegistry.spawnEgg("shorthorn_sculpin_spawn_egg", WildlifeEntities.SHORTHORN_SCULPIN,
        Species.SHORTHORN_SCULPIN.scientificName(), 0x4A3A2B, 0xB5402A);

    public static final Supplier<Item> ATLANTIC_COD_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_cod_spawn_egg", WildlifeEntities.ATLANTIC_COD, Species.ATLANTIC_COD.scientificName(), 0x8A7B4F,
        0xE8E3D0);

    public static final Supplier<Item> JAPANESE_HORSE_MACKEREL_SPAWN_EGG = ItemRegistry.spawnEgg("japanese_horse_mackerel_spawn_egg", WildlifeEntities.JAPANESE_HORSE_MACKEREL,
        Species.JAPANESE_HORSE_MACKEREL.scientificName(), 0x8C9368, 0xD9DCD0);

    public static final Supplier<Item> RED_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("red_seabream_spawn_egg", WildlifeEntities.RED_SEABREAM, Species.RED_SEABREAM.scientificName(), 0xC9685A,
        0x7FC4E8);

    public static final Supplier<Item> JAPANESE_AMBERJACK_SPAWN_EGG = ItemRegistry.spawnEgg("japanese_amberjack_spawn_egg", WildlifeEntities.JAPANESE_AMBERJACK,
        Species.JAPANESE_AMBERJACK.scientificName(), 0x3F5F73, 0xE0C24A);

    public static final Supplier<Item> ASIAN_SHEEPSHEAD_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("asian_sheepshead_wrasse_spawn_egg", WildlifeEntities.ASIAN_SHEEPSHEAD_WRASSE,
        Species.ASIAN_SHEEPSHEAD_WRASSE.scientificName(), 0x9A5A4C, 0xE8D3CB);

    public static final Supplier<Item> TIGER_PUFFERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("tiger_pufferfish_spawn_egg", WildlifeEntities.TIGER_PUFFERFISH, Species.TIGER_PUFFERFISH.scientificName(),
        0x33362F, 0xF0EFE6);

    public static final Supplier<Item> PACIFIC_SARDINE_SPAWN_EGG = ItemRegistry.spawnEgg("pacific_sardine_spawn_egg", WildlifeEntities.PACIFIC_SARDINE, Species.PACIFIC_SARDINE.scientificName(),
        0x3E6D78, 0xDDE2E0);

    public static final Supplier<Item> OLD_WIFE_SPAWN_EGG = ItemRegistry.spawnEgg("old_wife_spawn_egg", WildlifeEntities.OLD_WIFE, Species.OLD_WIFE.scientificName(), 0xE9E3D6, 0x2B2523);

    public static final Supplier<Item> EASTERN_BLUE_GROPER_SPAWN_EGG = ItemRegistry.spawnEgg("eastern_blue_groper_spawn_egg", WildlifeEntities.EASTERN_BLUE_GROPER,
        Species.EASTERN_BLUE_GROPER.scientificName(), 0x2F66B0, 0x8A5A3C);

    public static final Supplier<Item> PORT_JACKSON_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("port_jackson_shark_spawn_egg", WildlifeEntities.PORT_JACKSON_SHARK,
        Species.PORT_JACKSON_SHARK.scientificName(), 0x9C8B74, 0x3E332B);

    public static final Supplier<Item> AUSTRALIAN_SALMON_SPAWN_EGG = ItemRegistry.spawnEgg("australian_salmon_spawn_egg", WildlifeEntities.AUSTRALIAN_SALMON,
        Species.AUSTRALIAN_SALMON.scientificName(), 0x4C6B73, 0xD8D6C2);

    public static final Supplier<Item> SPOTTED_LANTERNFISH_SPAWN_EGG = ItemRegistry.spawnEgg("spotted_lanternfish_spawn_egg", WildlifeEntities.SPOTTED_LANTERNFISH,
        Species.SPOTTED_LANTERNFISH.scientificName(), 0x2B3F5C, 0x9FE0EE);

    public static final Supplier<Item> SLOANES_VIPERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("sloanes_viperfish_spawn_egg", WildlifeEntities.SLOANES_VIPERFISH,
        Species.SLOANES_VIPERFISH.scientificName(), 0x1B2430, 0x6F8FB0);

    public static final Supplier<Item> HUMPBACK_ANGLERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("humpback_anglerfish_spawn_egg", WildlifeEntities.HUMPBACK_ANGLERFISH,
        Species.HUMPBACK_ANGLERFISH.scientificName(), 0x1E1519, 0xBFEBE6);

    public static final Supplier<Item> GULPER_EEL_SPAWN_EGG = ItemRegistry.spawnEgg("gulper_eel_spawn_egg", WildlifeEntities.GULPER_EEL, Species.GULPER_EEL.scientificName(), 0x15131C, 0x4B3F6B);

    public static final Supplier<Item> TRIPODFISH_SPAWN_EGG = ItemRegistry.spawnEgg("tripodfish_spawn_egg", WildlifeEntities.TRIPODFISH, Species.TRIPODFISH.scientificName(), 0x9AA3A8, 0x3C4650);

    public static final Supplier<Item> ABYSSAL_GRENADIER_SPAWN_EGG = ItemRegistry.spawnEgg("abyssal_grenadier_spawn_egg", WildlifeEntities.ABYSSAL_GRENADIER,
        Species.ABYSSAL_GRENADIER.scientificName(), 0x5E5754, 0x2A2A33);

    public static final Supplier<Item> SOCKEYE_SALMON_SPAWN_EGG = ItemRegistry.spawnEgg("sockeye_salmon_spawn_egg", WildlifeEntities.SOCKEYE_SALMON, Species.SOCKEYE_SALMON.scientificName(), 0xC8301F,
        0x4F6B3A);

    public static final Supplier<Item> BULL_TROUT_SPAWN_EGG = ItemRegistry.spawnEgg("bull_trout_spawn_egg", WildlifeEntities.BULL_TROUT, Species.BULL_TROUT.scientificName(), 0x5D6442, 0xE8C27A);

    public static final Supplier<Item> WHITE_STURGEON_SPAWN_EGG = ItemRegistry.spawnEgg("white_sturgeon_spawn_egg", WildlifeEntities.WHITE_STURGEON, Species.WHITE_STURGEON.scientificName(), 0x7C7F7A,
        0xD9D6CB);

    public static final Supplier<Item> SIBERIAN_TAIMEN_SPAWN_EGG = ItemRegistry.spawnEgg("siberian_taimen_spawn_egg", WildlifeEntities.SIBERIAN_TAIMEN, Species.SIBERIAN_TAIMEN.scientificName(),
        0x6E6450, 0xC4402C);

    public static final Supplier<Item> ARCTIC_GRAYLING_SPAWN_EGG = ItemRegistry.spawnEgg("arctic_grayling_spawn_egg", WildlifeEntities.ARCTIC_GRAYLING, Species.ARCTIC_GRAYLING.scientificName(),
        0x75728A, 0xE07A4A);

    public static final Supplier<Item> SIBERIAN_STURGEON_SPAWN_EGG = ItemRegistry.spawnEgg("siberian_sturgeon_spawn_egg", WildlifeEntities.SIBERIAN_STURGEON,
        Species.SIBERIAN_STURGEON.scientificName(), 0x4A463F, 0xCFC7B0);

    public static final Supplier<Item> REDSIDE_SHINER_SPAWN_EGG = ItemRegistry.spawnEgg("redside_shiner_spawn_egg", WildlifeEntities.REDSIDE_SHINER, Species.REDSIDE_SHINER.scientificName(), 0x5B5F43,
        0xD2452F);

    public static final Supplier<Item> ELECTRIC_YELLOW_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("electric_yellow_cichlid_spawn_egg", WildlifeEntities.ELECTRIC_YELLOW_CICHLID,
        Species.ELECTRIC_YELLOW_CICHLID.scientificName(), 0xF6CF1E, 0x1E1A18);

    public static final Supplier<Item> ZEBRA_MBUNA_SPAWN_EGG = ItemRegistry.spawnEgg("zebra_mbuna_spawn_egg", WildlifeEntities.ZEBRA_MBUNA, Species.ZEBRA_MBUNA.scientificName(), 0x7FB4E0, 0x20242E);

    public static final Supplier<Item> VENUSTUS_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("venustus_cichlid_spawn_egg", WildlifeEntities.VENUSTUS_CICHLID, Species.VENUSTUS_CICHLID.scientificName(),
        0xE3C15A, 0x3E6FB5);

    public static final Supplier<Item> FRONTOSA_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("frontosa_cichlid_spawn_egg", WildlifeEntities.FRONTOSA_CICHLID, Species.FRONTOSA_CICHLID.scientificName(),
        0xDCE4EE, 0x23222B);

    public static final Supplier<Item> SHORE_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("shore_crab_spawn_egg", WildlifeEntities.SHORE_CRAB, Species.SHORE_CRAB.scientificName(), 0x4A5A2A, 0xC9B45A);

    public static final Supplier<Item> VEILED_ANGLEMOUTH_SPAWN_EGG = ItemRegistry.spawnEgg("veiled_anglemouth_spawn_egg", WildlifeEntities.VEILED_ANGLEMOUTH,
        Species.VEILED_ANGLEMOUTH.scientificName(), 0x2A211C, 0x8A7868);

    public static final Supplier<Item> PERUVIAN_ANCHOVETA_SPAWN_EGG = ItemRegistry.spawnEgg("peruvian_anchoveta_spawn_egg", WildlifeEntities.PERUVIAN_ANCHOVETA,
        Species.PERUVIAN_ANCHOVETA.scientificName(), 0x24507A, 0xD5DFE6);

    public static final Supplier<Item> ALASKA_POLLOCK_SPAWN_EGG = ItemRegistry.spawnEgg("alaska_pollock_spawn_egg", WildlifeEntities.ALASKA_POLLOCK, Species.ALASKA_POLLOCK.scientificName(), 0x5D5B45,
        0xC9CCC6);

    public static final Supplier<Item> SKIPJACK_TUNA_SPAWN_EGG = ItemRegistry.spawnEgg("skipjack_tuna_spawn_egg", WildlifeEntities.SKIPJACK_TUNA, Species.SKIPJACK_TUNA.scientificName(), 0x1F2F55,
        0xC4CED6);

    public static final Supplier<Item> FLATHEAD_GREY_MULLET_SPAWN_EGG = ItemRegistry.spawnEgg("flathead_grey_mullet_spawn_egg", WildlifeEntities.FLATHEAD_GREY_MULLET,
        Species.FLATHEAD_GREY_MULLET.scientificName(), 0x68727A, 0xD6D8CF);

    public static final Supplier<Item> LARGEHEAD_HAIRTAIL_SPAWN_EGG = ItemRegistry.spawnEgg("largehead_hairtail_spawn_egg", WildlifeEntities.LARGEHEAD_HAIRTAIL,
        Species.LARGEHEAD_HAIRTAIL.scientificName(), 0xB9C7D3, 0x4B5A6B);

    public static final Supplier<Item> THREE_SPINED_STICKLEBACK_SPAWN_EGG = ItemRegistry.spawnEgg("three_spined_stickleback_spawn_egg", WildlifeEntities.THREE_SPINED_STICKLEBACK,
        Species.THREE_SPINED_STICKLEBACK.scientificName(), 0x6F7B58, 0xD8452A);

    public static final Supplier<Item> WESTERN_MOSQUITOFISH_SPAWN_EGG = ItemRegistry.spawnEgg("western_mosquitofish_spawn_egg", WildlifeEntities.WESTERN_MOSQUITOFISH,
        Species.WESTERN_MOSQUITOFISH.scientificName(), 0x8B8763, 0x2E2C24);

    public static final Supplier<Item> GRASS_CARP_SPAWN_EGG = ItemRegistry.spawnEgg("grass_carp_spawn_egg", WildlifeEntities.GRASS_CARP, Species.GRASS_CARP.scientificName(), 0x7C7650, 0xD8D2AE);

    public static final Supplier<Item> SILVER_CARP_SPAWN_EGG = ItemRegistry.spawnEgg("silver_carp_spawn_egg", WildlifeEntities.SILVER_CARP, Species.SILVER_CARP.scientificName(), 0x8D9A93, 0xE4E8E4);

    public static final Supplier<Item> COMMON_BLEAK_SPAWN_EGG = ItemRegistry.spawnEgg("common_bleak_spawn_egg", WildlifeEntities.COMMON_BLEAK, Species.COMMON_BLEAK.scientificName(), 0x4E7468,
        0xE2E9EA);

    public static final Supplier<Item> LOGGERHEAD_TURTLE_SPAWN_EGG = ItemRegistry.spawnEgg("loggerhead_turtle_spawn_egg", WildlifeEntities.LOGGERHEAD_TURTLE,
        Species.LOGGERHEAD_TURTLE.scientificName(), 0x8A4B26, 0xE3C98A);

    public static final Supplier<Item> GREY_REEF_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("grey_reef_shark_spawn_egg", WildlifeEntities.GREY_REEF_SHARK, Species.GREY_REEF_SHARK.scientificName(),
        0x7C8288, 0xE9ECEA);

    public static final Supplier<Item> MOON_JELLYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("moon_jellyfish_spawn_egg", WildlifeEntities.MOON_JELLYFISH, Species.MOON_JELLYFISH.scientificName(), 0xC9DCEB,
        0xCE84BE);

    public static final Supplier<Item> MAUVE_STINGER_SPAWN_EGG = ItemRegistry.spawnEgg("mauve_stinger_spawn_egg", WildlifeEntities.MAUVE_STINGER, Species.MAUVE_STINGER.scientificName(), 0xC77FA6,
        0x7E3558);

    public static final Supplier<Item> BARREL_JELLYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("barrel_jellyfish_spawn_egg", WildlifeEntities.BARREL_JELLYFISH, Species.BARREL_JELLYFISH.scientificName(),
        0xDCE6EE, 0x4A3FA0);

    public static final Supplier<Item> FRIED_EGG_JELLYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("fried_egg_jellyfish_spawn_egg", WildlifeEntities.FRIED_EGG_JELLYFISH,
        Species.FRIED_EGG_JELLYFISH.scientificName(), 0xF0DDA0, 0xC8641E);

    public static final Supplier<Item> COMPASS_JELLYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("compass_jellyfish_spawn_egg", WildlifeEntities.COMPASS_JELLYFISH,
        Species.COMPASS_JELLYFISH.scientificName(), 0xEFE2C4, 0x7A3B1C);

    public static final Supplier<Item> LIONS_MANE_JELLYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("lions_mane_jellyfish_spawn_egg", WildlifeEntities.LIONS_MANE_JELLYFISH,
        Species.LIONS_MANE_JELLYFISH.scientificName(), 0xC98A62, 0x7E2E1C);

    public static final Supplier<Item> AUSTRALIAN_BOX_JELLYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("australian_box_jellyfish_spawn_egg", WildlifeEntities.AUSTRALIAN_BOX_JELLYFISH,
        Species.AUSTRALIAN_BOX_JELLYFISH.scientificName(), 0xC4DDE6, 0x7D86B8);

    public static final Supplier<Item> PORTUGUESE_MAN_O_WAR_SPAWN_EGG = ItemRegistry.spawnEgg("portuguese_man_o_war_spawn_egg", WildlifeEntities.PORTUGUESE_MAN_O_WAR,
        Species.PORTUGUESE_MAN_O_WAR.scientificName(), 0x6C8FD8, 0xD85FA8);

    public static final Supplier<Item> GILTHEAD_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("gilthead_seabream_spawn_egg", WildlifeEntities.GILTHEAD_SEABREAM,
        Species.GILTHEAD_SEABREAM.scientificName(), 0xA9B4BC, 0xE3B23C);

    public static final Supplier<Item> EAST_ATLANTIC_PEACOCK_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("east_atlantic_peacock_wrasse_spawn_egg", WildlifeEntities.EAST_ATLANTIC_PEACOCK_WRASSE,
        Species.EAST_ATLANTIC_PEACOCK_WRASSE.scientificName(), 0x9CA83A, 0x2B3FA8);

    public static final Supplier<Item> CARDINALFISH_SPAWN_EGG = ItemRegistry.spawnEgg("cardinalfish_spawn_egg", WildlifeEntities.CARDINALFISH, Species.CARDINALFISH.scientificName(), 0xD8432A,
        0x2A1612);

    public static final Supplier<Item> BIG_SCALE_SAND_SMELT_SPAWN_EGG = ItemRegistry.spawnEgg("big_scale_sand_smelt_spawn_egg", WildlifeEntities.BIG_SCALE_SAND_SMELT,
        Species.BIG_SCALE_SAND_SMELT.scientificName(), 0xB9C4A8, 0xF0F6FA);

    public static final Supplier<Item> BLACK_FACED_BLENNY_SPAWN_EGG = ItemRegistry.spawnEgg("black_faced_blenny_spawn_egg", WildlifeEntities.BLACK_FACED_BLENNY,
        Species.BLACK_FACED_BLENNY.scientificName(), 0xEFA81E, 0x14141C);

    public static final Supplier<Item> WIDE_EYED_FLOUNDER_SPAWN_EGG = ItemRegistry.spawnEgg("wide_eyed_flounder_spawn_egg", WildlifeEntities.WIDE_EYED_FLOUNDER,
        Species.WIDE_EYED_FLOUNDER.scientificName(), 0xA8987A, 0x5C86B8);

    public static final Supplier<Item> SERGEANT_MAJOR_SPAWN_EGG = ItemRegistry.spawnEgg("sergeant_major_spawn_egg", WildlifeEntities.SERGEANT_MAJOR, Species.SERGEANT_MAJOR.scientificName(), 0xF0D83A,
        0x1E2228);

    public static final Supplier<Item> GREAT_BARRACUDA_SPAWN_EGG = ItemRegistry.spawnEgg("great_barracuda_spawn_egg", WildlifeEntities.GREAT_BARRACUDA, Species.GREAT_BARRACUDA.scientificName(),
        0xAEB9BC, 0x2B3A40);

    public static final Supplier<Item> ATLANTIC_TARPON_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_tarpon_spawn_egg", WildlifeEntities.ATLANTIC_TARPON, Species.ATLANTIC_TARPON.scientificName(),
        0xC9D2D4, 0x4E6470);

    public static final Supplier<Item> QUEEN_ANGELFISH_SPAWN_EGG = ItemRegistry.spawnEgg("queen_angelfish_spawn_egg", WildlifeEntities.QUEEN_ANGELFISH, Species.QUEEN_ANGELFISH.scientificName(),
        0x2F86C4, 0xF5C832);

    public static final Supplier<Item> BARBERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("barberfish_spawn_egg", WildlifeEntities.BARBERFISH, Species.BARBERFISH.scientificName(), 0xE9D65A, 0x1D1B1A);

    // Before the usual egg, as with the goldfish.
    public static final Supplier<Item> GOLDEN_LEOPARD_GROUPER_SPAWN_EGG = variantEgg("leopard_grouper_spawn_egg", "golden", WildlifeEntities.LEOPARD_GROUPER, Species.LEOPARD_GROUPER.scientificName(),
        0xF6A81C, 0xFFD75A);

    public static final Supplier<Item> LEOPARD_GROUPER_SPAWN_EGG = ItemRegistry.spawnEgg("leopard_grouper_spawn_egg", WildlifeEntities.LEOPARD_GROUPER, Species.LEOPARD_GROUPER.scientificName(),
        0x6E6B52, 0xA2563A);

    public static final Supplier<Item> MEXICAN_HOGFISH_SPAWN_EGG = ItemRegistry.spawnEgg("mexican_hogfish_spawn_egg", WildlifeEntities.MEXICAN_HOGFISH, Species.MEXICAN_HOGFISH.scientificName(),
        0xC45A55, 0xF2C230);

    public static final Supplier<Item> PACIFIC_HERRING_SPAWN_EGG = ItemRegistry.spawnEgg("pacific_herring_spawn_egg", WildlifeEntities.PACIFIC_HERRING, Species.PACIFIC_HERRING.scientificName(),
        0x3F6A78, 0xD5DCDD);

    public static final Supplier<Item> PACIFIC_HALIBUT_SPAWN_EGG = ItemRegistry.spawnEgg("pacific_halibut_spawn_egg", WildlifeEntities.PACIFIC_HALIBUT, Species.PACIFIC_HALIBUT.scientificName(),
        0x4A4232, 0xE6E2D6);

    public static final Supplier<Item> BLIND_CAVE_TETRA_SPAWN_EGG = ItemRegistry.spawnEgg("blind_cave_tetra_spawn_egg", WildlifeEntities.BLIND_CAVE_TETRA, Species.BLIND_CAVE_TETRA.scientificName(),
        0xEFD3D6, 0xB7C9DC);

    public static final Supplier<Item> NORTHERN_CAVEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("northern_cavefish_spawn_egg", WildlifeEntities.NORTHERN_CAVEFISH,
        Species.NORTHERN_CAVEFISH.scientificName(), 0xF2DEDC, 0xD79A9C);

    public static final Supplier<Item> CONGO_BLIND_BARB_SPAWN_EGG = ItemRegistry.spawnEgg("congo_blind_barb_spawn_egg", WildlifeEntities.CONGO_BLIND_BARB, Species.CONGO_BLIND_BARB.scientificName(),
        0xF0CFCB, 0x9E4A5C);

    public static final Supplier<Item> EUROPEAN_CAVE_LOACH_SPAWN_EGG = ItemRegistry.spawnEgg("european_cave_loach_spawn_egg", WildlifeEntities.EUROPEAN_CAVE_LOACH,
        Species.EUROPEAN_CAVE_LOACH.scientificName(), 0xEDB49B, 0xC4685A);

    public static final Supplier<Item> HORNED_GOLDEN_LINE_BARBEL_SPAWN_EGG = ItemRegistry.spawnEgg("horned_golden_line_barbel_spawn_egg", WildlifeEntities.HORNED_GOLDEN_LINE_BARBEL,
        Species.HORNED_GOLDEN_LINE_BARBEL.scientificName(), 0xF0C06A, 0xC8574A);

    public static final Supplier<Item> PNAR_MAHSEER_SPAWN_EGG = ItemRegistry.spawnEgg("pnar_mahseer_spawn_egg", WildlifeEntities.PNAR_MAHSEER, Species.PNAR_MAHSEER.scientificName(), 0xEBD5DF,
        0xB5687F);

    public static final Supplier<Item> COMMON_GALAXIAS_SPAWN_EGG = ItemRegistry.spawnEgg("common_galaxias_spawn_egg", WildlifeEntities.COMMON_GALAXIAS, Species.COMMON_GALAXIAS.scientificName(),
        0x8E8A55, 0xE4E6DC);

    public static final Supplier<Item> CREOLE_PERCH_SPAWN_EGG = ItemRegistry.spawnEgg("creole_perch_spawn_egg", WildlifeEntities.CREOLE_PERCH, Species.CREOLE_PERCH.scientificName(), 0x87835A,
        0xD9D3B4);

    public static final Supplier<Item> TRAHIRA_SPAWN_EGG = ItemRegistry.spawnEgg("trahira_spawn_egg", WildlifeEntities.TRAHIRA, Species.TRAHIRA.scientificName(), 0x5E4C34, 0xB79C6C);

    public static final Supplier<Item> GOLDEN_DORADO_SPAWN_EGG = ItemRegistry.spawnEgg("golden_dorado_spawn_egg", WildlifeEntities.GOLDEN_DORADO, Species.GOLDEN_DORADO.scientificName(), 0xE0A92C,
        0x3A2F1C);

    public static final Supplier<Item> BLOODFIN_TETRA_SPAWN_EGG = ItemRegistry.spawnEgg("bloodfin_tetra_spawn_egg", WildlifeEntities.BLOODFIN_TETRA, Species.BLOODFIN_TETRA.scientificName(), 0xB9C9C4,
        0xC8202A);

    public static final Supplier<Item> SHORT_FINNED_EEL_SPAWN_EGG = ItemRegistry.spawnEgg("short_finned_eel_spawn_egg", WildlifeEntities.SHORT_FINNED_EEL, Species.SHORT_FINNED_EEL.scientificName(),
        0x5C5A32, 0xD8CF9C);

    public static final Supplier<Item> EASTERN_RAINBOWFISH_SPAWN_EGG = ItemRegistry.spawnEgg("eastern_rainbowfish_spawn_egg", WildlifeEntities.EASTERN_RAINBOWFISH,
        Species.EASTERN_RAINBOWFISH.scientificName(), 0x6FA7A0, 0xD9702C);

    public static final Supplier<Item> DESERT_PUPFISH_SPAWN_EGG = ItemRegistry.spawnEgg("desert_pupfish_spawn_egg", WildlifeEntities.DESERT_PUPFISH, Species.DESERT_PUPFISH.scientificName(), 0x3E8FD0,
        0xF0C22E);

    public static final Supplier<Item> COLORADO_PIKEMINNOW_SPAWN_EGG = ItemRegistry.spawnEgg("colorado_pikeminnow_spawn_egg", WildlifeEntities.COLORADO_PIKEMINNOW,
        Species.COLORADO_PIKEMINNOW.scientificName(), 0x7D8562, 0xE3DFC6);

    public static final Supplier<Item> RAZORBACK_SUCKER_SPAWN_EGG = ItemRegistry.spawnEgg("razorback_sucker_spawn_egg", WildlifeEntities.RAZORBACK_SUCKER, Species.RAZORBACK_SUCKER.scientificName(),
        0x4B4128, 0xE08A2C);

    public static final Supplier<Item> GOLIATH_TIGERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("goliath_tigerfish_spawn_egg", WildlifeEntities.GOLIATH_TIGERFISH,
        Species.GOLIATH_TIGERFISH.scientificName(), 0x9AA6A8, 0xB23A2A);

    public static final Supplier<Item> LARGEMOUTH_YELLOWFISH_SPAWN_EGG = ItemRegistry.spawnEgg("largemouth_yellowfish_spawn_egg", WildlifeEntities.LARGEMOUTH_YELLOWFISH,
        Species.LARGEMOUTH_YELLOWFISH.scientificName(), 0xB59A4A, 0x6A6338);

    public static final Supplier<Item> VUNDU_SPAWN_EGG = ItemRegistry.spawnEgg("vundu_spawn_egg", WildlifeEntities.VUNDU, Species.VUNDU.scientificName(), 0x4C463A, 0xB8AC92);

    public static final Supplier<Item> ROSY_BARB_SPAWN_EGG = ItemRegistry.spawnEgg("rosy_barb_spawn_egg", WildlifeEntities.ROSY_BARB, Species.ROSY_BARB.scientificName(), 0xD8574A, 0xD9C489);

    public static final Supplier<Item> GOONCH_SPAWN_EGG = ItemRegistry.spawnEgg("goonch_spawn_egg", WildlifeEntities.GOONCH, Species.GOONCH.scientificName(), 0x7A6A4C, 0x2E261C);

    public static final Supplier<Item> CONGO_TETRA_SPAWN_EGG = ItemRegistry.spawnEgg("congo_tetra_spawn_egg", WildlifeEntities.CONGO_TETRA, Species.CONGO_TETRA.scientificName(), 0x3FA7B8, 0xE08A3C);

    public static final Supplier<Item> UPSIDE_DOWN_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("upside_down_catfish_spawn_egg", WildlifeEntities.UPSIDE_DOWN_CATFISH,
        Species.UPSIDE_DOWN_CATFISH.scientificName(), 0x6E5238, 0xD9C39A);

    public static final Supplier<Item> CHUBBYHEAD_BARB_SPAWN_EGG = ItemRegistry.spawnEgg("chubbyhead_barb_spawn_egg", WildlifeEntities.CHUBBYHEAD_BARB, Species.CHUBBYHEAD_BARB.scientificName(),
        0x8C8A5A, 0xE2B93B);

    public static final Supplier<Item> BLUE_WHALE_SPAWN_EGG = ItemRegistry.spawnEgg("blue_whale_spawn_egg", WildlifeEntities.BLUE_WHALE, Species.BLUE_WHALE.scientificName(), 0x5B7488, 0xA9BAC4);

    public static final Supplier<Item> SPERM_WHALE_SPAWN_EGG = ItemRegistry.spawnEgg("sperm_whale_spawn_egg", WildlifeEntities.SPERM_WHALE, Species.SPERM_WHALE.scientificName(), 0x4E4742, 0x9A9088);

    public static final Supplier<Item> WHALE_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("whale_shark_spawn_egg", WildlifeEntities.WHALE_SHARK, Species.WHALE_SHARK.scientificName(), 0x3F5266, 0xE6E9DC);

    public static final Supplier<Item> GREAT_WHITE_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("great_white_shark_spawn_egg", WildlifeEntities.GREAT_WHITE_SHARK,
        Species.GREAT_WHITE_SHARK.scientificName(), 0x6E757C, 0xF1F1EC);

    public static final Supplier<Item> TIGER_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("tiger_shark_spawn_egg", WildlifeEntities.TIGER_SHARK, Species.TIGER_SHARK.scientificName(), 0x7D7B6C, 0x3E3C35);

    public static final Supplier<Item> GREAT_HAMMERHEAD_SPAWN_EGG = ItemRegistry.spawnEgg("great_hammerhead_spawn_egg", WildlifeEntities.GREAT_HAMMERHEAD, Species.GREAT_HAMMERHEAD.scientificName(),
        0x80775F, 0xDCD5C3);

    public static final Supplier<Item> BULL_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("bull_shark_spawn_egg", WildlifeEntities.BULL_SHARK, Species.BULL_SHARK.scientificName(), 0x868B8A, 0xDEDDD4);

    public static final Supplier<Item> BLUE_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("blue_shark_spawn_egg", WildlifeEntities.BLUE_SHARK, Species.BLUE_SHARK.scientificName(), 0x2C4E9E, 0xE8EDF1);

    public static final Supplier<Item> ARABIAN_KILLIFISH_SPAWN_EGG = ItemRegistry.spawnEgg("arabian_killifish_spawn_egg", WildlifeEntities.ARABIAN_KILLIFISH,
        Species.ARABIAN_KILLIFISH.scientificName(), 0x8FA6A8, 0x2E2E34);

    public static final Supplier<Item> MANGAR_SPAWN_EGG = ItemRegistry.spawnEgg("mangar_spawn_egg", WildlifeEntities.MANGAR, Species.MANGAR.scientificName(), 0xA9A88C, 0xD08A3E);

    public static final Supplier<Item> MEDAKA_SPAWN_EGG = ItemRegistry.spawnEgg("medaka_spawn_egg", WildlifeEntities.MEDAKA, Species.MEDAKA.scientificName(), 0xA59A6A, 0xE8ECE4);

    public static final Supplier<Item> BLOTCHED_SNAKEHEAD_SPAWN_EGG = ItemRegistry.spawnEgg("blotched_snakehead_spawn_egg", WildlifeEntities.BLOTCHED_SNAKEHEAD,
        Species.BLOTCHED_SNAKEHEAD.scientificName(), 0x7A6A3E, 0x1F1C18);

    public static final Supplier<Item> SAILFIN_MOLLY_SPAWN_EGG = ItemRegistry.spawnEgg("sailfin_molly_spawn_egg", WildlifeEntities.SAILFIN_MOLLY, Species.SAILFIN_MOLLY.scientificName(), 0x7E9A8E,
        0xE07B2A);

    public static final Supplier<Item> ALLIGATOR_GAR_SPAWN_EGG = ItemRegistry.spawnEgg("alligator_gar_spawn_egg", WildlifeEntities.ALLIGATOR_GAR, Species.ALLIGATOR_GAR.scientificName(), 0x4E4A34,
        0xC9BE94);

    public static final Supplier<Item> MARBLED_LUNGFISH_SPAWN_EGG = ItemRegistry.spawnEgg("marbled_lungfish_spawn_egg", WildlifeEntities.MARBLED_LUNGFISH, Species.MARBLED_LUNGFISH.scientificName(),
        0x5E5E5A, 0xB9AE8E);

    public static final Supplier<Item> CAPELIN_SPAWN_EGG = ItemRegistry.spawnEgg("capelin_spawn_egg", WildlifeEntities.CAPELIN, Species.CAPELIN.scientificName(), 0x5F7F78, 0xDDE6E8);

    public static final Supplier<Item> PACIFIC_COD_SPAWN_EGG = ItemRegistry.spawnEgg("pacific_cod_spawn_egg", WildlifeEntities.PACIFIC_COD, Species.PACIFIC_COD.scientificName(), 0x8A7358, 0xE6DDCC);

    public static final Supplier<Item> SKINNYCHEEK_LANTERNFISH_SPAWN_EGG = ItemRegistry.spawnEgg("skinnycheek_lanternfish_spawn_egg", WildlifeEntities.SKINNYCHEEK_LANTERNFISH,
        Species.SKINNYCHEEK_LANTERNFISH.scientificName(), 0x9A8078, 0xBFE4F2);

    public static final Supplier<Item> COMMON_JACK_MACKEREL_SPAWN_EGG = ItemRegistry.spawnEgg("common_jack_mackerel_spawn_egg", WildlifeEntities.COMMON_JACK_MACKEREL,
        Species.COMMON_JACK_MACKEREL.scientificName(), 0x5C7A78, 0xE3E6DA);

    public static final Supplier<Item> FRENCH_ANGELFISH_SPAWN_EGG = ItemRegistry.spawnEgg("french_angelfish_spawn_egg", WildlifeEntities.FRENCH_ANGELFISH, Species.FRENCH_ANGELFISH.scientificName(),
        0x2A2F38, 0xE3B92F);

    public static final Supplier<Item> STOPLIGHT_PARROTFISH_SPAWN_EGG = ItemRegistry.spawnEgg("stoplight_parrotfish_spawn_egg", WildlifeEntities.STOPLIGHT_PARROTFISH,
        Species.STOPLIGHT_PARROTFISH.scientificName(), 0x2FA58E, 0xD8452F);

    public static final Supplier<Item> ATLANTIC_BLUE_TANG_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_blue_tang_spawn_egg", WildlifeEntities.ATLANTIC_BLUE_TANG,
        Species.ATLANTIC_BLUE_TANG.scientificName(), 0x2F62C4, 0xF2E6A0);

    public static final Supplier<Item> YELLOWTAIL_SNAPPER_SPAWN_EGG = ItemRegistry.spawnEgg("yellowtail_snapper_spawn_egg", WildlifeEntities.YELLOWTAIL_SNAPPER,
        Species.YELLOWTAIL_SNAPPER.scientificName(), 0xA9B8D6, 0xF2C21B);

    public static final Supplier<Item> NASSAU_GROUPER_SPAWN_EGG = ItemRegistry.spawnEgg("nassau_grouper_spawn_egg", WildlifeEntities.NASSAU_GROUPER, Species.NASSAU_GROUPER.scientificName(), 0xC9B79A,
        0x5A4030);

    public static final Supplier<Item> GREEN_MORAY_SPAWN_EGG = ItemRegistry.spawnEgg("green_moray_spawn_egg", WildlifeEntities.GREEN_MORAY, Species.GREEN_MORAY.scientificName(), 0x5E7D2A, 0xB3C24A);

    public static final Supplier<Item> SOUTHERN_STINGRAY_SPAWN_EGG = ItemRegistry.spawnEgg("southern_stingray_spawn_egg", WildlifeEntities.SOUTHERN_STINGRAY,
        Species.SOUTHERN_STINGRAY.scientificName(), 0x6E6553, 0xEDEAE2);

    public static final Supplier<Item> COMMON_STINGRAY_SPAWN_EGG = ItemRegistry.spawnEgg("common_stingray_spawn_egg", WildlifeEntities.COMMON_STINGRAY, Species.COMMON_STINGRAY.scientificName(),
        0x8A8262, 0xC9A63A);

    public static final Supplier<Item> BLUESPOTTED_RIBBONTAIL_RAY_SPAWN_EGG = ItemRegistry.spawnEgg("bluespotted_ribbontail_ray_spawn_egg", WildlifeEntities.BLUESPOTTED_RIBBONTAIL_RAY,
        Species.BLUESPOTTED_RIBBONTAIL_RAY.scientificName(), 0xB08A3A, 0x2F7DE0);

    public static final Supplier<Item> OCELLATE_RIVER_STINGRAY_SPAWN_EGG = ItemRegistry.spawnEgg("ocellate_river_stingray_spawn_egg", WildlifeEntities.OCELLATE_RIVER_STINGRAY,
        Species.OCELLATE_RIVER_STINGRAY.scientificName(), 0x5B4B38, 0xE8A94A);

    public static final Supplier<Item> BLACKTIP_REEF_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("blacktip_reef_shark_spawn_egg", WildlifeEntities.BLACKTIP_REEF_SHARK,
        Species.BLACKTIP_REEF_SHARK.scientificName(), 0xA08E72, 0x1E1C1A);

    public static final Supplier<Item> NURSE_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("nurse_shark_spawn_egg", WildlifeEntities.NURSE_SHARK, Species.NURSE_SHARK.scientificName(), 0x8C6B47, 0xC9AE86);

    public static final Supplier<Item> SHORTFIN_MAKO_SPAWN_EGG = ItemRegistry.spawnEgg("shortfin_mako_spawn_egg", WildlifeEntities.SHORTFIN_MAKO, Species.SHORTFIN_MAKO.scientificName(), 0x2F4A78,
        0xEEF1F2);

    public static final Supplier<Item> CRUCIAN_CARP_SPAWN_EGG = ItemRegistry.spawnEgg("crucian_carp_spawn_egg", WildlifeEntities.CRUCIAN_CARP, Species.CRUCIAN_CARP.scientificName(), 0xA9852F,
        0xC4622D);

    public static final Supplier<Item> EUROPEAN_BITTERLING_SPAWN_EGG = ItemRegistry.spawnEgg("european_bitterling_spawn_egg", WildlifeEntities.EUROPEAN_BITTERLING,
        Species.EUROPEAN_BITTERLING.scientificName(), 0xB9C2BE, 0x3FA79B);

    public static final Supplier<Item> EUROPEAN_WEATHERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("european_weatherfish_spawn_egg", WildlifeEntities.EUROPEAN_WEATHERFISH,
        Species.EUROPEAN_WEATHERFISH.scientificName(), 0x4A3420, 0xC79A45);

    public static final Supplier<Item> COMMON_BARBEL_SPAWN_EGG = ItemRegistry.spawnEgg("common_barbel_spawn_egg", WildlifeEntities.COMMON_BARBEL, Species.COMMON_BARBEL.scientificName(), 0x8A7340,
        0xD2703A);

    public static final Supplier<Item> EURASIAN_MINNOW_SPAWN_EGG = ItemRegistry.spawnEgg("eurasian_minnow_spawn_egg", WildlifeEntities.EURASIAN_MINNOW, Species.EURASIAN_MINNOW.scientificName(),
        0x6E6A3C, 0xC23B2E);

    public static final Supplier<Item> BURBOT_SPAWN_EGG = ItemRegistry.spawnEgg("burbot_spawn_egg", WildlifeEntities.BURBOT, Species.BURBOT.scientificName(), 0x7A6534, 0x2E2415);

    public static final Supplier<Item> WHITE_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("white_seabream_spawn_egg", WildlifeEntities.WHITE_SEABREAM, Species.WHITE_SEABREAM.scientificName(), 0xC4C8C6,
        0x26262A);

    public static final Supplier<Item> BOGUE_SPAWN_EGG = ItemRegistry.spawnEgg("bogue_spawn_egg", WildlifeEntities.BOGUE, Species.BOGUE.scientificName(), 0x7F96A0, 0xD8C060);

    public static final Supplier<Item> BROWN_MEAGRE_SPAWN_EGG = ItemRegistry.spawnEgg("brown_meagre_spawn_egg", WildlifeEntities.BROWN_MEAGRE, Species.BROWN_MEAGRE.scientificName(), 0x5E5238,
        0xD2C03C);

    public static final Supplier<Item> COMMON_DENTEX_SPAWN_EGG = ItemRegistry.spawnEgg("common_dentex_spawn_egg", WildlifeEntities.COMMON_DENTEX, Species.COMMON_DENTEX.scientificName(), 0x7E8CA0,
        0x35C0D8);

    public static final Supplier<Item> JOHN_DORY_SPAWN_EGG = ItemRegistry.spawnEgg("john_dory_spawn_egg", WildlifeEntities.JOHN_DORY, Species.JOHN_DORY.scientificName(), 0xA08C4C, 0x1E1C1A);

    public static final Supplier<Item> GREATER_WEEVER_SPAWN_EGG = ItemRegistry.spawnEgg("greater_weever_spawn_egg", WildlifeEntities.GREATER_WEEVER, Species.GREATER_WEEVER.scientificName(), 0xB49A68,
        0x141414);

    public static final Supplier<Item> ATLANTIC_MENHADEN_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_menhaden_spawn_egg", WildlifeEntities.ATLANTIC_MENHADEN,
        Species.ATLANTIC_MENHADEN.scientificName(), 0xB9BE9A, 0x2B3A36);

    public static final Supplier<Item> STRIPED_BASS_SPAWN_EGG = ItemRegistry.spawnEgg("striped_bass_spawn_egg", WildlifeEntities.STRIPED_BASS, Species.STRIPED_BASS.scientificName(), 0xC9CFC6,
        0x2A2F2B);

    public static final Supplier<Item> BLUEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("bluefish_spawn_egg", WildlifeEntities.BLUEFISH, Species.BLUEFISH.scientificName(), 0x7E9A94, 0xD9DFDA);

    public static final Supplier<Item> BLACK_SEA_BASS_SPAWN_EGG = ItemRegistry.spawnEgg("black_sea_bass_spawn_egg", WildlifeEntities.BLACK_SEA_BASS, Species.BLACK_SEA_BASS.scientificName(), 0x3A3B45,
        0xA9B7C4);

    public static final Supplier<Item> TAUTOG_SPAWN_EGG = ItemRegistry.spawnEgg("tautog_spawn_egg", WildlifeEntities.TAUTOG, Species.TAUTOG.scientificName(), 0x4A4238, 0xD8D6CE);

    public static final Supplier<Item> ATLANTIC_BLUEFIN_TUNA_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_bluefin_tuna_spawn_egg", WildlifeEntities.ATLANTIC_BLUEFIN_TUNA,
        Species.ATLANTIC_BLUEFIN_TUNA.scientificName(), 0x1F3350, 0xE3C93B);

    public static final Supplier<Item> GIANT_PACIFIC_OCTOPUS_SPAWN_EGG = ItemRegistry.spawnEgg("giant_pacific_octopus_spawn_egg", WildlifeEntities.GIANT_PACIFIC_OCTOPUS,
        Species.GIANT_PACIFIC_OCTOPUS.scientificName(), 0x8E2F22, 0xC98A5A);

    public static final Supplier<Item> WOLF_EEL_SPAWN_EGG = ItemRegistry.spawnEgg("wolf_eel_spawn_egg", WildlifeEntities.WOLF_EEL, Species.WOLF_EEL.scientificName(), 0x6E6A66, 0x1F2229);

    public static final Supplier<Item> LEOPARD_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("leopard_shark_spawn_egg", WildlifeEntities.LEOPARD_SHARK, Species.LEOPARD_SHARK.scientificName(), 0xA39C8C,
        0x2E2B2A);

    public static final Supplier<Item> KELP_GREENLING_SPAWN_EGG = ItemRegistry.spawnEgg("kelp_greenling_spawn_egg", WildlifeEntities.KELP_GREENLING, Species.KELP_GREENLING.scientificName(), 0x6B5B45,
        0x4FA3D1);

    public static final Supplier<Item> KELP_BASS_SPAWN_EGG = ItemRegistry.spawnEgg("kelp_bass_spawn_egg", WildlifeEntities.KELP_BASS, Species.KELP_BASS.scientificName(), 0x6A5C3A, 0xD8CBA0);

    public static final Supplier<Item> BLACKSMITH_SPAWN_EGG = ItemRegistry.spawnEgg("blacksmith_spawn_egg", WildlifeEntities.BLACKSMITH, Species.BLACKSMITH.scientificName(), 0x55677A, 0xD98A3A);

    public static final Supplier<Item> LONG_SNOUTED_SEAHORSE_SPAWN_EGG = ItemRegistry.spawnEgg("long_snouted_seahorse_spawn_egg", WildlifeEntities.LONG_SNOUTED_SEAHORSE,
        Species.LONG_SNOUTED_SEAHORSE.scientificName(), 0x8A7A34, 0xF0EBCB);

    public static final Supplier<Item> COMMON_CUTTLEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("common_cuttlefish_spawn_egg", WildlifeEntities.COMMON_CUTTLEFISH,
        Species.COMMON_CUTTLEFISH.scientificName(), 0x7A5B3C, 0xE6DCC4);

    public static final Supplier<Item> EUROPEAN_ANCHOVY_SPAWN_EGG = ItemRegistry.spawnEgg("european_anchovy_spawn_egg", WildlifeEntities.EUROPEAN_ANCHOVY, Species.EUROPEAN_ANCHOVY.scientificName(),
        0x35606E, 0xD5DEE2);

    public static final Supplier<Item> ATLANTIC_BONITO_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_bonito_spawn_egg", WildlifeEntities.ATLANTIC_BONITO, Species.ATLANTIC_BONITO.scientificName(),
        0x2F4E66, 0xC9D3D8);

    public static final Supplier<Item> TURBOT_SPAWN_EGG = ItemRegistry.spawnEgg("turbot_spawn_egg", WildlifeEntities.TURBOT, Species.TURBOT.scientificName(), 0x7A6A4C, 0x3F3526);

    public static final Supplier<Item> ROUND_GOBY_SPAWN_EGG = ItemRegistry.spawnEgg("round_goby_spawn_egg", WildlifeEntities.ROUND_GOBY, Species.ROUND_GOBY.scientificName(), 0x8A7448, 0x2A2420);

    public static final Supplier<Item> SPINY_DOGFISH_SPAWN_EGG = ItemRegistry.spawnEgg("spiny_dogfish_spawn_egg", WildlifeEntities.SPINY_DOGFISH, Species.SPINY_DOGFISH.scientificName(), 0x6C7176,
        0xE6E8E8);

    public static final Supplier<Item> BELUGA_STURGEON_SPAWN_EGG = ItemRegistry.spawnEgg("beluga_sturgeon_spawn_egg", WildlifeEntities.BELUGA_STURGEON, Species.BELUGA_STURGEON.scientificName(),
        0x4E565C, 0xCFCBBF);

    public static final Supplier<Item> EUROPEAN_EEL_SPAWN_EGG = ItemRegistry.spawnEgg("european_eel_spawn_egg", WildlifeEntities.EUROPEAN_EEL, Species.EUROPEAN_EEL.scientificName(), 0x706D38,
        0xFCEA9E);

    public static final Supplier<Item> EUROPEAN_GRAYLING_SPAWN_EGG = ItemRegistry.spawnEgg("european_grayling_spawn_egg", WildlifeEntities.EUROPEAN_GRAYLING,
        Species.EUROPEAN_GRAYLING.scientificName(), 0xB9BBA0, 0x86465C);

    public static final Supplier<Item> ASP_SPAWN_EGG = ItemRegistry.spawnEgg("asp_spawn_egg", WildlifeEntities.ASP, Species.ASP.scientificName(), 0xA9B5AF, 0xC4685A);

    public static final Supplier<Item> COMMON_NASE_SPAWN_EGG = ItemRegistry.spawnEgg("common_nase_spawn_egg", WildlifeEntities.COMMON_NASE, Species.COMMON_NASE.scientificName(), 0x9DABA3, 0xE0643C);

    public static final Supplier<Item> EUROPEAN_BULLHEAD_SPAWN_EGG = ItemRegistry.spawnEgg("european_bullhead_spawn_egg", WildlifeEntities.EUROPEAN_BULLHEAD,
        Species.EUROPEAN_BULLHEAD.scientificName(), 0x8C6E48, 0x36291E);

    public static final Supplier<Item> HUCHEN_SPAWN_EGG = ItemRegistry.spawnEgg("huchen_spawn_egg", WildlifeEntities.HUCHEN, Species.HUCHEN.scientificName(), 0x8E5A3C, 0x2C2822);

    public static final Supplier<Item> BLUEGILL_SPAWN_EGG = ItemRegistry.spawnEgg("bluegill_spawn_egg", WildlifeEntities.BLUEGILL, Species.BLUEGILL.scientificName(), 0x7C8C62, 0x2E3F6B);

    public static final Supplier<Item> SMALLMOUTH_BASS_SPAWN_EGG = ItemRegistry.spawnEgg("smallmouth_bass_spawn_egg", WildlifeEntities.SMALLMOUTH_BASS, Species.SMALLMOUTH_BASS.scientificName(),
        0xB4964A, 0x382C18);

    public static final Supplier<Item> YELLOW_PERCH_SPAWN_EGG = ItemRegistry.spawnEgg("yellow_perch_spawn_egg", WildlifeEntities.YELLOW_PERCH, Species.YELLOW_PERCH.scientificName(), 0xD2AE36,
        0x34380F);

    public static final Supplier<Item> WALLEYE_SPAWN_EGG = ItemRegistry.spawnEgg("walleye_spawn_egg", WildlifeEntities.WALLEYE, Species.WALLEYE.scientificName(), 0xA8924A, 0x2E2D1A);

    public static final Supplier<Item> MUSKELLUNGE_SPAWN_EGG = ItemRegistry.spawnEgg("muskellunge_spawn_egg", WildlifeEntities.MUSKELLUNGE, Species.MUSKELLUNGE.scientificName(), 0xC8CCA6, 0x46482E);

    public static final Supplier<Item> BOWFIN_SPAWN_EGG = ItemRegistry.spawnEgg("bowfin_spawn_egg", WildlifeEntities.BOWFIN, Species.BOWFIN.scientificName(), 0x6E6638, 0x2C2818);

    public static final Supplier<Item> AMERICAN_PADDLEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("american_paddlefish_spawn_egg", WildlifeEntities.AMERICAN_PADDLEFISH,
        Species.AMERICAN_PADDLEFISH.scientificName(), 0x56606F, 0xDEDCD6);

    public static final Supplier<Item> CUTTHROAT_TROUT_SPAWN_EGG = ItemRegistry.spawnEgg("cutthroat_trout_spawn_egg", WildlifeEntities.CUTTHROAT_TROUT, Species.CUTTHROAT_TROUT.scientificName(),
        0xC29A3E, 0xD8401F);

    public static final Supplier<Item> ELECTRIC_EEL_SPAWN_EGG = ItemRegistry.spawnEgg("electric_eel_spawn_egg", WildlifeEntities.ELECTRIC_EEL, Species.ELECTRIC_EEL.scientificName(), 0x564B3E,
        0xCE7640);

    public static final Supplier<Item> OSCAR_SPAWN_EGG = ItemRegistry.spawnEgg("oscar_spawn_egg", WildlifeEntities.OSCAR, Species.OSCAR.scientificName(), 0x3B3728, 0xE27026);

    public static final Supplier<Item> SILVER_AROWANA_SPAWN_EGG = ItemRegistry.spawnEgg("silver_arowana_spawn_egg", WildlifeEntities.SILVER_AROWANA, Species.SILVER_AROWANA.scientificName(), 0xD3DEDC,
        0xCE7E72);

    public static final Supplier<Item> PAYARA_SPAWN_EGG = ItemRegistry.spawnEgg("payara_spawn_egg", WildlifeEntities.PAYARA, Species.PAYARA.scientificName(), 0xC9D8DC, 0x1E2024);

    public static final Supplier<Item> MARBLED_HATCHETFISH_SPAWN_EGG = ItemRegistry.spawnEgg("marbled_hatchetfish_spawn_egg", WildlifeEntities.MARBLED_HATCHETFISH,
        Species.MARBLED_HATCHETFISH.scientificName(), 0xD8E6E4, 0x362A24);

    public static final Supplier<Item> BANDED_ARCHERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("banded_archerfish_spawn_egg", WildlifeEntities.BANDED_ARCHERFISH,
        Species.BANDED_ARCHERFISH.scientificName(), 0xE2E4D2, 0x1A181A);

    public static final Supplier<Item> GIANT_SNAKEHEAD_SPAWN_EGG = ItemRegistry.spawnEgg("giant_snakehead_spawn_egg", WildlifeEntities.GIANT_SNAKEHEAD, Species.GIANT_SNAKEHEAD.scientificName(),
        0x20222F, 0xA6CCC4);

    public static final Supplier<Item> MEKONG_GIANT_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("mekong_giant_catfish_spawn_egg", WildlifeEntities.MEKONG_GIANT_CATFISH,
        Species.MEKONG_GIANT_CATFISH.scientificName(), 0x6B6F7D, 0xECECEC);

    public static final Supplier<Item> PEARL_GOURAMI_SPAWN_EGG = ItemRegistry.spawnEgg("pearl_gourami_spawn_egg", WildlifeEntities.PEARL_GOURAMI, Species.PEARL_GOURAMI.scientificName(), 0xA98560,
        0xF06A30);

    public static final Supplier<Item> KRIBENSIS_SPAWN_EGG = ItemRegistry.spawnEgg("kribensis_spawn_egg", WildlifeEntities.KRIBENSIS, Species.KRIBENSIS.scientificName(), 0xC9A45A, 0xB01E48);

    public static final Supplier<Item> LONGFIN_BANNERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("longfin_bannerfish_spawn_egg", WildlifeEntities.LONGFIN_BANNERFISH,
        Species.LONGFIN_BANNERFISH.scientificName(), 0xFDFDFC, 0x221B20);

    public static final Supplier<Item> MANDARINFISH_SPAWN_EGG = ItemRegistry.spawnEgg("mandarinfish_spawn_egg", WildlifeEntities.MANDARINFISH, Species.MANDARINFISH.scientificName(), 0x14A6A2,
        0xF0702A);

    public static final Supplier<Item> YELLOW_TANG_SPAWN_EGG = ItemRegistry.spawnEgg("yellow_tang_spawn_egg", WildlifeEntities.YELLOW_TANG, Species.YELLOW_TANG.scientificName(), 0xFFDE12, 0xFFFFFF);

    public static final Supplier<Item> CLOWN_TRIGGERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("clown_triggerfish_spawn_egg", WildlifeEntities.CLOWN_TRIGGERFISH,
        Species.CLOWN_TRIGGERFISH.scientificName(), 0x1F1C26, 0xFAA616);

    public static final Supplier<Item> COPPERBAND_BUTTERFLYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("copperband_butterflyfish_spawn_egg", WildlifeEntities.COPPERBAND_BUTTERFLYFISH,
        Species.COPPERBAND_BUTTERFLYFISH.scientificName(), 0xEEF3F8, 0xE87A10);

    public static final Supplier<Item> FOXFACE_RABBITFISH_SPAWN_EGG = ItemRegistry.spawnEgg("foxface_rabbitfish_spawn_egg", WildlifeEntities.FOXFACE_RABBITFISH,
        Species.FOXFACE_RABBITFISH.scientificName(), 0xFFD90E, 0x21202B);

    public static final Supplier<Item> BLUESTREAK_CLEANER_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("bluestreak_cleaner_wrasse_spawn_egg", WildlifeEntities.BLUESTREAK_CLEANER_WRASSE,
        Species.BLUESTREAK_CLEANER_WRASSE.scientificName(), 0x5CB2FF, 0x171622);

    public static final Supplier<Item> BANGGAI_CARDINALFISH_SPAWN_EGG = ItemRegistry.spawnEgg("banggai_cardinalfish_spawn_egg", WildlifeEntities.BANGGAI_CARDINALFISH,
        Species.BANGGAI_CARDINALFISH.scientificName(), 0xE9E0CC, 0x18161E);

    public static final Supplier<Item> BLUE_GREEN_CHROMIS_SPAWN_EGG = ItemRegistry.spawnEgg("blue_green_chromis_spawn_egg", WildlifeEntities.BLUE_GREEN_CHROMIS,
        Species.BLUE_GREEN_CHROMIS.scientificName(), 0x72F0C0, 0x348EFF);

    public static final Supplier<Item> YELLOW_BOXFISH_SPAWN_EGG = ItemRegistry.spawnEgg("yellow_boxfish_spawn_egg", WildlifeEntities.YELLOW_BOXFISH, Species.YELLOW_BOXFISH.scientificName(), 0xF5C82A,
        0x26242A);

    public static final Supplier<Item> YELLOW_CHINESE_TRUMPETFISH_SPAWN_EGG = variantEgg("chinese_trumpetfish_spawn_egg", "yellow", WildlifeEntities.CHINESE_TRUMPETFISH,
        Species.CHINESE_TRUMPETFISH.scientificName(), 0xF2C81E, 0xFFF0A0);

    public static final Supplier<Item> CHINESE_TRUMPETFISH_SPAWN_EGG = ItemRegistry.spawnEgg("chinese_trumpetfish_spawn_egg", WildlifeEntities.CHINESE_TRUMPETFISH,
        Species.CHINESE_TRUMPETFISH.scientificName(), 0x8E5E40, 0xF0DCBE);

    public static final Supplier<Item> GIANT_MORAY_SPAWN_EGG = ItemRegistry.spawnEgg("giant_moray_spawn_egg", WildlifeEntities.GIANT_MORAY, Species.GIANT_MORAY.scientificName(), 0xAA8459, 0x442F25);

    public static final Supplier<Item> LONGFIN_BATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("longfin_batfish_spawn_egg", WildlifeEntities.LONGFIN_BATFISH, Species.LONGFIN_BATFISH.scientificName(),
        0xD8DFDB, 0x3B3630);

    public static final Supplier<Item> REEF_STONEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("reef_stonefish_spawn_egg", WildlifeEntities.REEF_STONEFISH, Species.REEF_STONEFISH.scientificName(), 0x80624A,
        0xD07A88);

    public static final Supplier<Item> WHITETIP_REEF_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("whitetip_reef_shark_spawn_egg", WildlifeEntities.WHITETIP_REEF_SHARK,
        Species.WHITETIP_REEF_SHARK.scientificName(), 0x80776C, 0xFAFAF6);

    public static final Supplier<Item> GREEN_SEA_TURTLE_SPAWN_EGG = ItemRegistry.spawnEgg("green_sea_turtle_spawn_egg", WildlifeEntities.GREEN_SEA_TURTLE, Species.GREEN_SEA_TURTLE.scientificName(),
        0x66583A, 0xE0D096);

    public static final Supplier<Item> WEST_INDIAN_OCEAN_COELACANTH_SPAWN_EGG = ItemRegistry.spawnEgg("west_indian_ocean_coelacanth_spawn_egg", WildlifeEntities.WEST_INDIAN_OCEAN_COELACANTH,
        Species.WEST_INDIAN_OCEAN_COELACANTH.scientificName(), 0x3F5880, 0xCCDDEC);

    public static final Supplier<Item> QUEEN_TRIGGERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("queen_triggerfish_spawn_egg", WildlifeEntities.QUEEN_TRIGGERFISH,
        Species.QUEEN_TRIGGERFISH.scientificName(), 0x8E8F5E, 0x5CB4FF);

    public static final Supplier<Item> ROYAL_GRAMMA_SPAWN_EGG = ItemRegistry.spawnEgg("royal_gramma_spawn_egg", WildlifeEntities.ROYAL_GRAMMA, Species.ROYAL_GRAMMA.scientificName(), 0x8A36F0,
        0xFFC81E);

    public static final Supplier<Item> FOUREYE_BUTTERFLYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("foureye_butterflyfish_spawn_egg", WildlifeEntities.FOUREYE_BUTTERFLYFISH,
        Species.FOUREYE_BUTTERFLYFISH.scientificName(), 0xE6E8F0, 0x1A1A26);

    public static final Supplier<Item> SPOTTED_EAGLE_RAY_SPAWN_EGG = ItemRegistry.spawnEgg("spotted_eagle_ray_spawn_egg", WildlifeEntities.SPOTTED_EAGLE_RAY,
        Species.SPOTTED_EAGLE_RAY.scientificName(), 0x252935, 0xE4E9EE);

    public static final Supplier<Item> HOGFISH_SPAWN_EGG = ItemRegistry.spawnEgg("hogfish_spawn_egg", WildlifeEntities.HOGFISH, Species.HOGFISH.scientificName(), 0xF0D8CC, 0x54292A);

    public static final Supplier<Item> FRENCH_GRUNT_SPAWN_EGG = ItemRegistry.spawnEgg("french_grunt_spawn_egg", WildlifeEntities.FRENCH_GRUNT, Species.FRENCH_GRUNT.scientificName(), 0xBFE3F5,
        0xFFD016);

    public static final Supplier<Item> GIANT_MANTA_RAY_SPAWN_EGG = ItemRegistry.spawnEgg("giant_manta_ray_spawn_egg", WildlifeEntities.GIANT_MANTA_RAY, Species.GIANT_MANTA_RAY.scientificName(),
        0x212126, 0xEEEFEE);

    public static final Supplier<Item> EUROPEAN_CONGER_SPAWN_EGG = ItemRegistry.spawnEgg("european_conger_spawn_egg", WildlifeEntities.EUROPEAN_CONGER, Species.EUROPEAN_CONGER.scientificName(),
        0x5E6379, 0xE4E5E2);

    public static final Supplier<Item> BALLAN_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("ballan_wrasse_spawn_egg", WildlifeEntities.BALLAN_WRASSE, Species.BALLAN_WRASSE.scientificName(), 0x7A7434,
        0xE0943C);

    public static final Supplier<Item> TUB_GURNARD_SPAWN_EGG = ItemRegistry.spawnEgg("tub_gurnard_spawn_egg", WildlifeEntities.TUB_GURNARD, Species.TUB_GURNARD.scientificName(), 0xC4633F, 0x2688FA);

    public static final Supplier<Item> MONKFISH_SPAWN_EGG = ItemRegistry.spawnEgg("monkfish_spawn_egg", WildlifeEntities.MONKFISH, Species.MONKFISH.scientificName(), 0x8A6B44, 0x3E2C1F);

    public static final Supplier<Item> THORNBACK_RAY_SPAWN_EGG = ItemRegistry.spawnEgg("thornback_ray_spawn_egg", WildlifeEntities.THORNBACK_RAY, Species.THORNBACK_RAY.scientificName(), 0x98856D,
        0xDECEA4);

    public static final Supplier<Item> BASKING_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("basking_shark_spawn_egg", WildlifeEntities.BASKING_SHARK, Species.BASKING_SHARK.scientificName(), 0x6E6859,
        0xA9A593);

    public static final Supplier<Item> WHITING_SPAWN_EGG = ItemRegistry.spawnEgg("whiting_spawn_egg", WildlifeEntities.WHITING, Species.WHITING.scientificName(), 0x7A7452, 0xE6E8E9);

    public static final Supplier<Item> EUROPEAN_HAKE_SPAWN_EGG = ItemRegistry.spawnEgg("european_hake_spawn_egg", WildlifeEntities.EUROPEAN_HAKE, Species.EUROPEAN_HAKE.scientificName(), 0xC4CAD4,
        0x4A4E56);

    public static final Supplier<Item> GREATER_AMBERJACK_SPAWN_EGG = ItemRegistry.spawnEgg("greater_amberjack_spawn_egg", WildlifeEntities.GREATER_AMBERJACK,
        Species.GREATER_AMBERJACK.scientificName(), 0x8E9BA2, 0xDCAC68);

    public static final Supplier<Item> BLACK_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("black_seabream_spawn_egg", WildlifeEntities.BLACK_SEABREAM, Species.BLACK_SEABREAM.scientificName(), 0xAAB6BC,
        0xC8A442);

    public static final Supplier<Item> OCEAN_SUNFISH_SPAWN_EGG = ItemRegistry.spawnEgg("ocean_sunfish_spawn_egg", WildlifeEntities.OCEAN_SUNFISH, Species.OCEAN_SUNFISH.scientificName(), 0x6E7278,
        0xDDE5EA);

    public static final Supplier<Item> ATLANTIC_SALMON_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_salmon_spawn_egg", WildlifeEntities.ATLANTIC_SALMON, Species.ATLANTIC_SALMON.scientificName(),
        0xC3D3DA, 0x2F4A50);

    public static final Supplier<Item> CHINOOK_SALMON_SPAWN_EGG = ItemRegistry.spawnEgg("chinook_salmon_spawn_egg", WildlifeEntities.CHINOOK_SALMON, Species.CHINOOK_SALMON.scientificName(), 0xA9BAC4,
        0x2F5A60);

    public static final Supplier<Item> BLACK_ROCKFISH_SPAWN_EGG = ItemRegistry.spawnEgg("black_rockfish_spawn_egg", WildlifeEntities.BLACK_ROCKFISH, Species.BLACK_ROCKFISH.scientificName(), 0x3A3E44,
        0xB2B5B2);

    public static final Supplier<Item> AUSTRALASIAN_SNAPPER_SPAWN_EGG = ItemRegistry.spawnEgg("australasian_snapper_spawn_egg", WildlifeEntities.AUSTRALASIAN_SNAPPER,
        Species.AUSTRALASIAN_SNAPPER.scientificName(), 0xC98B7F, 0x74D0FA);

    public static final Supplier<Item> MACKEREL_ICEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("mackerel_icefish_spawn_egg", WildlifeEntities.MACKEREL_ICEFISH, Species.MACKEREL_ICEFISH.scientificName(),
        0xC6CFD4, 0x3A404A);

    public static final Supplier<Item> EDIBLE_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("edible_crab_spawn_egg", WildlifeEntities.EDIBLE_CRAB, Species.EDIBLE_CRAB.scientificName(), 0xA0563A, 0x2A2121);

    public static final Supplier<Item> SWORDFISH_SPAWN_EGG = ItemRegistry.spawnEgg("swordfish_spawn_egg", WildlifeEntities.SWORDFISH, Species.SWORDFISH.scientificName(), 0x3A3A52, 0xE4DFDE);

    public static final Supplier<Item> INDO_PACIFIC_SAILFISH_SPAWN_EGG = ItemRegistry.spawnEgg("indo_pacific_sailfish_spawn_egg", WildlifeEntities.INDO_PACIFIC_SAILFISH,
        Species.INDO_PACIFIC_SAILFISH.scientificName(), 0x1F3C86, 0x7EB0EC);

    public static final Supplier<Item> ATLANTIC_HALIBUT_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_halibut_spawn_egg", WildlifeEntities.ATLANTIC_HALIBUT, Species.ATLANTIC_HALIBUT.scientificName(),
        0x55482E, 0xB29C68);

    public static final Supplier<Item> ORCA_SPAWN_EGG = ItemRegistry.spawnEgg("orca_spawn_egg", WildlifeEntities.ORCA, Species.ORCA.scientificName(), 0x1D1E23, 0xF0F2F1);

    public static final Supplier<Item> GIANT_CUTTLEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("giant_cuttlefish_spawn_egg", WildlifeEntities.GIANT_CUTTLEFISH, Species.GIANT_CUTTLEFISH.scientificName(),
        0x8A5952, 0xD4BA9E);

    public static final Supplier<Item> ROOSTERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("roosterfish_spawn_egg", WildlifeEntities.ROOSTERFISH, Species.ROOSTERFISH.scientificName(), 0xC6D6DE, 0x2B2F39);

    public static final Supplier<Item> HAWKSBILL_TURTLE_SPAWN_EGG = ItemRegistry.spawnEgg("hawksbill_turtle_spawn_egg", WildlifeEntities.HAWKSBILL_TURTLE, Species.HAWKSBILL_TURTLE.scientificName(),
        0xC88A3A, 0x38221D);

    public static final Supplier<Item> SHARPSNOUT_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("sharpsnout_seabream_spawn_egg", WildlifeEntities.SHARPSNOUT_SEABREAM,
        Species.SHARPSNOUT_SEABREAM.scientificName(), 0xC9CFC8, 0x2E2A28);

    public static final Supplier<Item> CHUM_SALMON_SPAWN_EGG = ItemRegistry.spawnEgg("chum_salmon_spawn_egg", WildlifeEntities.CHUM_SALMON, Species.CHUM_SALMON.scientificName(), 0x4C8A9C, 0x74223E);

    public static final Supplier<Item> CANARY_ROCKFISH_SPAWN_EGG = ItemRegistry.spawnEgg("canary_rockfish_spawn_egg", WildlifeEntities.CANARY_ROCKFISH, Species.CANARY_ROCKFISH.scientificName(),
        0xE87A22, 0xD8CAC0);

    public static final Supplier<Item> BAT_RAY_SPAWN_EGG = ItemRegistry.spawnEgg("bat_ray_spawn_egg", WildlifeEntities.BAT_RAY, Species.BAT_RAY.scientificName(), 0x584B39, 0xEEEDE6);

    public static final Supplier<Item> COBIA_SPAWN_EGG = ItemRegistry.spawnEgg("cobia_spawn_egg", WildlifeEntities.COBIA, Species.COBIA.scientificName(), 0x4E4233, 0xE6E0CE);

    public static final Supplier<Item> DUNGENESS_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("dungeness_crab_spawn_egg", WildlifeEntities.DUNGENESS_CRAB, Species.DUNGENESS_CRAB.scientificName(), 0x83534A,
        0xF4E2BE);

    public static final Supplier<Item> ARCTIC_CHAR_SPAWN_EGG = ItemRegistry.spawnEgg("arctic_char_spawn_egg", WildlifeEntities.ARCTIC_CHAR, Species.ARCTIC_CHAR.scientificName(), 0x5E7C80, 0xFF6A2A);

    public static final Supplier<Item> BELUGA_WHALE_SPAWN_EGG = ItemRegistry.spawnEgg("beluga_whale_spawn_egg", WildlifeEntities.BELUGA_WHALE, Species.BELUGA_WHALE.scientificName(), 0xF6F4EC,
        0xB4BEC4);

    public static final Supplier<Item> NARWHAL_SPAWN_EGG = ItemRegistry.spawnEgg("narwhal_spawn_egg", WildlifeEntities.NARWHAL, Species.NARWHAL.scientificName(), 0xC9C7C0, 0x2B2829);

    public static final Supplier<Item> HUMPBACK_WHALE_SPAWN_EGG = ItemRegistry.spawnEgg("humpback_whale_spawn_egg", WildlifeEntities.HUMPBACK_WHALE, Species.HUMPBACK_WHALE.scientificName(), 0x3B3F46,
        0xE2E7E8);

    public static final Supplier<Item> WEEDY_SEADRAGON_SPAWN_EGG = ItemRegistry.spawnEgg("weedy_seadragon_spawn_egg", WildlifeEntities.WEEDY_SEADRAGON, Species.WEEDY_SEADRAGON.scientificName(),
        0xCC7420, 0xF4C84A);

    public static final Supplier<Item> BLACK_CRAPPIE_SPAWN_EGG = ItemRegistry.spawnEgg("black_crappie_spawn_egg", WildlifeEntities.BLACK_CRAPPIE, Species.BLACK_CRAPPIE.scientificName(), 0xA9BE9C,
        0x22282A);

    public static final Supplier<Item> LAKE_STURGEON_SPAWN_EGG = ItemRegistry.spawnEgg("lake_sturgeon_spawn_egg", WildlifeEntities.LAKE_STURGEON, Species.LAKE_STURGEON.scientificName(), 0x5F5846,
        0xD4CDBA);

    public static final Supplier<Item> CARDINAL_TETRA_SPAWN_EGG = ItemRegistry.spawnEgg("cardinal_tetra_spawn_egg", WildlifeEntities.CARDINAL_TETRA, Species.CARDINAL_TETRA.scientificName(), 0xE02A1E,
        0x24CEFF);

    public static final Supplier<Item> ELECTRIC_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("electric_catfish_spawn_egg", WildlifeEntities.ELECTRIC_CATFISH, Species.ELECTRIC_CATFISH.scientificName(),
        0x7A6659, 0x2B2425);

    public static final Supplier<Item> AFRICAN_BUTTERFLYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("african_butterflyfish_spawn_egg", WildlifeEntities.AFRICAN_BUTTERFLYFISH,
        Species.AFRICAN_BUTTERFLYFISH.scientificName(), 0xA8763E, 0x3A2620);

    public static final Supplier<Item> GIANT_FRESHWATER_STINGRAY_SPAWN_EGG = ItemRegistry.spawnEgg("giant_freshwater_stingray_spawn_egg", WildlifeEntities.GIANT_FRESHWATER_STINGRAY,
        Species.GIANT_FRESHWATER_STINGRAY.scientificName(), 0x796A5A, 0xECE6DC);

    public static final Supplier<Item> ROHU_SPAWN_EGG = ItemRegistry.spawnEgg("rohu_spawn_egg", WildlifeEntities.ROHU, Species.ROHU.scientificName(), 0xA9B9CF, 0xBE6848);

    public static final Supplier<Item> JAPANESE_EEL_SPAWN_EGG = ItemRegistry.spawnEgg("japanese_eel_spawn_egg", WildlifeEntities.JAPANESE_EEL, Species.JAPANESE_EEL.scientificName(), 0x5A5836,
        0xF2E8C0);

    public static final Supplier<Item> SPOTTED_SARATOGA_SPAWN_EGG = ItemRegistry.spawnEgg("spotted_saratoga_spawn_egg", WildlifeEntities.SPOTTED_SARATOGA, Species.SPOTTED_SARATOGA.scientificName(),
        0x8E9660, 0xD87444);

    public static final Supplier<Item> SOOTY_GRUNTER_SPAWN_EGG = ItemRegistry.spawnEgg("sooty_grunter_spawn_egg", WildlifeEntities.SOOTY_GRUNTER, Species.SOOTY_GRUNTER.scientificName(), 0x4A443E,
        0xA07E58);

    public static final Supplier<Item> GREATER_BLUE_RINGED_OCTOPUS_SPAWN_EGG = ItemRegistry.spawnEgg("greater_blue_ringed_octopus_spawn_egg", WildlifeEntities.GREATER_BLUE_RINGED_OCTOPUS,
        Species.GREATER_BLUE_RINGED_OCTOPUS.scientificName(), 0xE6C88C, 0x1C70F0);

    public static final Supplier<Item> BOTTLENOSE_DOLPHIN_SPAWN_EGG = ItemRegistry.spawnEgg("bottlenose_dolphin_spawn_egg", WildlifeEntities.BOTTLENOSE_DOLPHIN,
        Species.BOTTLENOSE_DOLPHIN.scientificName(), 0x565E69, 0xF4F0EC);

    public static final Supplier<Item> BALA_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("bala_shark_spawn_egg", WildlifeEntities.BALA_SHARK, Species.BALA_SHARK.scientificName(), 0xC9CEC8, 0x17171A);

    public static final Supplier<Item> EMPEROR_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("emperor_cichlid_spawn_egg", WildlifeEntities.EMPEROR_CICHLID, Species.EMPEROR_CICHLID.scientificName(),
        0xC9B25A, 0x3E4A3A);

    public static final Supplier<Item> CUCKOO_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("cuckoo_catfish_spawn_egg", WildlifeEntities.CUCKOO_CATFISH, Species.CUCKOO_CATFISH.scientificName(), 0xD8B98A,
        0x1E1714);

    public static final Supplier<Item> PRINCESS_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("princess_cichlid_spawn_egg", WildlifeEntities.PRINCESS_CICHLID, Species.PRINCESS_CICHLID.scientificName(),
        0xCDB79A, 0x6FA3C8);

    public static final Supplier<Item> WHITE_SPOTTED_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("white_spotted_cichlid_spawn_egg", WildlifeEntities.WHITE_SPOTTED_CICHLID,
        Species.WHITE_SPOTTED_CICHLID.scientificName(), 0x23252E, 0xE8E6D8);

    public static final Supplier<Item> SARDINE_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("sardine_cichlid_spawn_egg", WildlifeEntities.SARDINE_CICHLID, Species.SARDINE_CICHLID.scientificName(),
        0x8C7F6E, 0xF0C22E);

    public static final Supplier<Item> AUSTRALIAN_BASS_SPAWN_EGG = ItemRegistry.spawnEgg("australian_bass_spawn_egg", WildlifeEntities.AUSTRALIAN_BASS, Species.AUSTRALIAN_BASS.scientificName(),
        0x6E6B3F, 0xC9B977);

    public static final Supplier<Item> SILVER_PERCH_SPAWN_EGG = ItemRegistry.spawnEgg("silver_perch_spawn_egg", WildlifeEntities.SILVER_PERCH, Species.SILVER_PERCH.scientificName(), 0xB9C0C4,
        0x59636B);

    public static final Supplier<Item> SPANGLED_PERCH_SPAWN_EGG = ItemRegistry.spawnEgg("spangled_perch_spawn_egg", WildlifeEntities.SPANGLED_PERCH, Species.SPANGLED_PERCH.scientificName(), 0xA9A79A,
        0xB5602E);

    public static final Supplier<Item> BOESEMANS_RAINBOWFISH_SPAWN_EGG = ItemRegistry.spawnEgg("boesemans_rainbowfish_spawn_egg", WildlifeEntities.BOESEMANS_RAINBOWFISH,
        Species.BOESEMANS_RAINBOWFISH.scientificName(), 0x3F5F8C, 0xF08A24);

    public static final Supplier<Item> PURPLE_SPOTTED_GUDGEON_SPAWN_EGG = ItemRegistry.spawnEgg("purple_spotted_gudgeon_spawn_egg", WildlifeEntities.PURPLE_SPOTTED_GUDGEON,
        Species.PURPLE_SPOTTED_GUDGEON.scientificName(), 0x8A6A52, 0xB23A5A);

    public static final Supplier<Item> COHO_SALMON_SPAWN_EGG = ItemRegistry.spawnEgg("coho_salmon_spawn_egg", WildlifeEntities.COHO_SALMON, Species.COHO_SALMON.scientificName(), 0x7E8F96, 0xB3322E);

    public static final Supplier<Item> PINK_SALMON_SPAWN_EGG = ItemRegistry.spawnEgg("pink_salmon_spawn_egg", WildlifeEntities.PINK_SALMON, Species.PINK_SALMON.scientificName(), 0x8C9A86, 0xD9A6A0);

    public static final Supplier<Item> HUMPBACK_CHUB_SPAWN_EGG = ItemRegistry.spawnEgg("humpback_chub_spawn_egg", WildlifeEntities.HUMPBACK_CHUB, Species.HUMPBACK_CHUB.scientificName(), 0x8E9A93,
        0xD98A4E);

    public static final Supplier<Item> GOLDEN_TROUT_SPAWN_EGG = ItemRegistry.spawnEgg("golden_trout_spawn_egg", WildlifeEntities.GOLDEN_TROUT, Species.GOLDEN_TROUT.scientificName(), 0xE0A526,
        0xC23A22);

    public static final Supplier<Item> SACRAMENTO_PERCH_SPAWN_EGG = ItemRegistry.spawnEgg("sacramento_perch_spawn_egg", WildlifeEntities.SACRAMENTO_PERCH, Species.SACRAMENTO_PERCH.scientificName(),
        0x7C7A5C, 0x2F3026);

    public static final Supplier<Item> CHINESE_SUCKER_SPAWN_EGG = ItemRegistry.spawnEgg("chinese_sucker_spawn_egg", WildlifeEntities.CHINESE_SUCKER, Species.CHINESE_SUCKER.scientificName(), 0x5A3A3E,
        0xC0574A);

    public static final Supplier<Item> PARADISE_FISH_SPAWN_EGG = ItemRegistry.spawnEgg("paradise_fish_spawn_egg", WildlifeEntities.PARADISE_FISH, Species.PARADISE_FISH.scientificName(), 0x2E7F9E,
        0xD2482C);

    public static final Supplier<Item> WHITE_CLOUD_MOUNTAIN_MINNOW_SPAWN_EGG = ItemRegistry.spawnEgg("white_cloud_mountain_minnow_spawn_egg", WildlifeEntities.WHITE_CLOUD_MOUNTAIN_MINNOW,
        Species.WHITE_CLOUD_MOUNTAIN_MINNOW.scientificName(), 0x8A7A4A, 0xD6452E);

    public static final Supplier<Item> YELLOWCHEEK_SPAWN_EGG = ItemRegistry.spawnEgg("yellowcheek_spawn_egg", WildlifeEntities.YELLOWCHEEK, Species.YELLOWCHEEK.scientificName(), 0x9FA79A, 0xE2B33A);

    public static final Supplier<Item> YELLOW_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("yellow_catfish_spawn_egg", WildlifeEntities.YELLOW_CATFISH, Species.YELLOW_CATFISH.scientificName(), 0xB99A3A,
        0x3A3218);

    public static final Supplier<Item> NOBLE_CRAYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("noble_crayfish_spawn_egg", WildlifeEntities.NOBLE_CRAYFISH, Species.NOBLE_CRAYFISH.scientificName(), 0x4A3322,
        0xA3432B);

    public static final Supplier<Item> COMMON_PRAWN_SPAWN_EGG = ItemRegistry.spawnEgg("common_prawn_spawn_egg", WildlifeEntities.COMMON_PRAWN, Species.COMMON_PRAWN.scientificName(), 0xC9B79A,
        0x7A3B22);

    public static final Supplier<Item> EUROPEAN_SQUID_SPAWN_EGG = ItemRegistry.spawnEgg("european_squid_spawn_egg", WildlifeEntities.EUROPEAN_SQUID, Species.EUROPEAN_SQUID.scientificName(), 0xB5533F,
        0xE8D3C4);

    public static final Supplier<Item> ALPINE_NEWT_SPAWN_EGG = ItemRegistry.spawnEgg("alpine_newt_spawn_egg", WildlifeEntities.ALPINE_NEWT, Species.ALPINE_NEWT.scientificName(), 0x4E6478, 0xE8741E);

    public static final Supplier<Item> EUROPEAN_POND_TURTLE_SPAWN_EGG = ItemRegistry.spawnEgg("european_pond_turtle_spawn_egg", WildlifeEntities.EUROPEAN_POND_TURTLE,
        Species.EUROPEAN_POND_TURTLE.scientificName(), 0x23211C, 0xD9B93B);

    public static final Supplier<Item> RED_STARFISH_SPAWN_EGG = ItemRegistry.spawnEgg("red_starfish_spawn_egg", WildlifeEntities.RED_STARFISH, Species.RED_STARFISH.scientificName(), 0xD9361A,
        0x7E1410);

    public static final Supplier<Item> SOUTHERN_BLUE_DEVIL_SPAWN_EGG = ItemRegistry.spawnEgg("southern_blue_devil_spawn_egg", WildlifeEntities.SOUTHERN_BLUE_DEVIL,
        Species.SOUTHERN_BLUE_DEVIL.scientificName(), 0x24409E, 0x7FB4F2);

    public static final Supplier<Item> SENATOR_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("senator_wrasse_spawn_egg", WildlifeEntities.SENATOR_WRASSE, Species.SENATOR_WRASSE.scientificName(), 0x8A4A35,
        0x74B52E);

    public static final Supplier<Item> SPOTTED_WOBBEGONG_SPAWN_EGG = ItemRegistry.spawnEgg("spotted_wobbegong_spawn_egg", WildlifeEntities.SPOTTED_WOBBEGONG,
        Species.SPOTTED_WOBBEGONG.scientificName(), 0x7A6A3C, 0xD8CFA6);

    public static final Supplier<Item> KING_GEORGE_WHITING_SPAWN_EGG = ItemRegistry.spawnEgg("king_george_whiting_spawn_egg", WildlifeEntities.KING_GEORGE_WHITING,
        Species.KING_GEORGE_WHITING.scientificName(), 0xC9B68A, 0x7A4A2C);

    public static final Supplier<Item> MADO_SPAWN_EGG = ItemRegistry.spawnEgg("mado_spawn_egg", WildlifeEntities.MADO, Species.MADO.scientificName(), 0xE9E4CC, 0x5A3E28);

    public static final Supplier<Item> PINECONEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("pineconefish_spawn_egg", WildlifeEntities.PINECONEFISH, Species.PINECONEFISH.scientificName(), 0xE8C23A,
        0x241C14);

    public static final Supplier<Item> BARRED_KNIFEJAW_SPAWN_EGG = ItemRegistry.spawnEgg("barred_knifejaw_spawn_egg", WildlifeEntities.BARRED_KNIFEJAW, Species.BARRED_KNIFEJAW.scientificName(),
        0xC8CCD0, 0x1E1E22);

    public static final Supplier<Item> PACIFIC_SAURY_SPAWN_EGG = ItemRegistry.spawnEgg("pacific_saury_spawn_egg", WildlifeEntities.PACIFIC_SAURY, Species.PACIFIC_SAURY.scientificName(), 0x2E5C7E,
        0xD9E4EA);

    public static final Supplier<Item> OLIVE_FLOUNDER_SPAWN_EGG = ItemRegistry.spawnEgg("olive_flounder_spawn_egg", WildlifeEntities.OLIVE_FLOUNDER, Species.OLIVE_FLOUNDER.scientificName(), 0x5E5230,
        0xE4DEC4);

    public static final Supplier<Item> THREADSAIL_FILEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("threadsail_filefish_spawn_egg", WildlifeEntities.THREADSAIL_FILEFISH,
        Species.THREADSAIL_FILEFISH.scientificName(), 0x9A8A62, 0x4A3A26);

    public static final Supplier<Item> DEVILS_HOLE_PUPFISH_SPAWN_EGG = ItemRegistry.spawnEgg("devils_hole_pupfish_spawn_egg", WildlifeEntities.DEVILS_HOLE_PUPFISH,
        Species.DEVILS_HOLE_PUPFISH.scientificName(), 0x3E6FB5, 0xB79A55);

    public static final Supplier<Item> IPORANGA_BLIND_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("iporanga_blind_catfish_spawn_egg", WildlifeEntities.IPORANGA_BLIND_CATFISH,
        Species.IPORANGA_BLIND_CATFISH.scientificName(), 0xE8C9B8, 0xC98F86);

    public static final Supplier<Item> SOMALI_CAVEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("somali_cavefish_spawn_egg", WildlifeEntities.SOMALI_CAVEFISH, Species.SOMALI_CAVEFISH.scientificName(),
        0xF0C3B0, 0xE08E84);

    public static final Supplier<Item> BLIND_GUDGEON_SPAWN_EGG = ItemRegistry.spawnEgg("blind_gudgeon_spawn_egg", WildlifeEntities.BLIND_GUDGEON, Species.BLIND_GUDGEON.scientificName(), 0xF2DAD2,
        0xD98C86);

    public static final Supplier<Item> RIPON_BARBEL_SPAWN_EGG = ItemRegistry.spawnEgg("ripon_barbel_spawn_egg", WildlifeEntities.RIPON_BARBEL, Species.RIPON_BARBEL.scientificName(), 0x9A8C50,
        0xE0925E);

    public static final Supplier<Item> NINGU_SPAWN_EGG = ItemRegistry.spawnEgg("ningu_spawn_egg", WildlifeEntities.NINGU, Species.NINGU.scientificName(), 0x8C8450, 0xE59A4A);

    public static final Supplier<Item> SOUTHERN_MOUTHBROODER_SPAWN_EGG = ItemRegistry.spawnEgg("southern_mouthbrooder_spawn_egg", WildlifeEntities.SOUTHERN_MOUTHBROODER,
        Species.SOUTHERN_MOUTHBROODER.scientificName(), 0xC9A93C, 0xE2662E);

    public static final Supplier<Item> SMALLMOUTH_YELLOWFISH_SPAWN_EGG = ItemRegistry.spawnEgg("smallmouth_yellowfish_spawn_egg", WildlifeEntities.SMALLMOUTH_YELLOWFISH,
        Species.SMALLMOUTH_YELLOWFISH.scientificName(), 0xC4A23E, 0x6E6430);

    public static final Supplier<Item> ORANGE_RIVER_MUDFISH_SPAWN_EGG = ItemRegistry.spawnEgg("orange_river_mudfish_spawn_egg", WildlifeEntities.ORANGE_RIVER_MUDFISH,
        Species.ORANGE_RIVER_MUDFISH.scientificName(), 0x6F7268, 0x3D403C);

    public static final Supplier<Item> ROCK_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("rock_catfish_spawn_egg", WildlifeEntities.ROCK_CATFISH, Species.ROCK_CATFISH.scientificName(), 0x7A6038,
        0x4A3A22);

    public static final Supplier<Item> SNOW_TROUT_SPAWN_EGG = ItemRegistry.spawnEgg("snow_trout_spawn_egg", WildlifeEntities.SNOW_TROUT, Species.SNOW_TROUT.scientificName(), 0x7F8678, 0xD8D6C4);

    public static final Supplier<Item> SUCKER_HEAD_SPAWN_EGG = ItemRegistry.spawnEgg("sucker_head_spawn_egg", WildlifeEntities.SUCKER_HEAD, Species.SUCKER_HEAD.scientificName(), 0x6E7440, 0x3C4026);

    public static final Supplier<Item> DWARF_SNAKEHEAD_SPAWN_EGG = ItemRegistry.spawnEgg("dwarf_snakehead_spawn_egg", WildlifeEntities.DWARF_SNAKEHEAD, Species.DWARF_SNAKEHEAD.scientificName(),
        0x6B5A3A, 0xE0A34C);

    public static final Supplier<Item> PEJERREY_SPAWN_EGG = ItemRegistry.spawnEgg("pejerrey_spawn_egg", WildlifeEntities.PEJERREY, Species.PEJERREY.scientificName(), 0xB9C8C4, 0x6F8F98);

    public static final Supplier<Item> STREAKED_PROCHILOD_SPAWN_EGG = ItemRegistry.spawnEgg("streaked_prochilod_spawn_egg", WildlifeEntities.STREAKED_PROCHILOD,
        Species.STREAKED_PROCHILOD.scientificName(), 0x9AA08C, 0xD9B95A);

    public static final Supplier<Item> SPOTTED_SORUBIM_SPAWN_EGG = ItemRegistry.spawnEgg("spotted_sorubim_spawn_egg", WildlifeEntities.SPOTTED_SORUBIM, Species.SPOTTED_SORUBIM.scientificName(),
        0x7C7A6C, 0x23221E);

    public static final Supplier<Item> CHANCHITO_SPAWN_EGG = ItemRegistry.spawnEgg("chanchito_spawn_egg", WildlifeEntities.CHANCHITO, Species.CHANCHITO.scientificName(), 0x8A8438, 0x26261C);

    public static final Supplier<Item> ANTARCTIC_KRILL_SPAWN_EGG = ItemRegistry.spawnEgg("antarctic_krill_spawn_egg", WildlifeEntities.ANTARCTIC_KRILL, Species.ANTARCTIC_KRILL.scientificName(),
        0xF0A78C, 0xD6452F);

    public static final Supplier<Item> BLACK_ROCKCOD_SPAWN_EGG = ItemRegistry.spawnEgg("black_rockcod_spawn_egg", WildlifeEntities.BLACK_ROCKCOD, Species.BLACK_ROCKCOD.scientificName(), 0x3E4240,
        0xA89A5C);

    public static final Supplier<Item> ANTARCTIC_SPINY_PLUNDERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("antarctic_spiny_plunderfish_spawn_egg", WildlifeEntities.ANTARCTIC_SPINY_PLUNDERFISH,
        Species.ANTARCTIC_SPINY_PLUNDERFISH.scientificName(), 0xB07A4E, 0x5A3A2C);

    public static final Supplier<Item> ANTARCTIC_SEA_STAR_SPAWN_EGG = ItemRegistry.spawnEgg("antarctic_sea_star_spawn_egg", WildlifeEntities.ANTARCTIC_SEA_STAR,
        Species.ANTARCTIC_SEA_STAR.scientificName(), 0xB5273C, 0xF0B7A8);

    public static final Supplier<Item> IDE_SPAWN_EGG = ItemRegistry.spawnEgg("ide_spawn_egg", WildlifeEntities.IDE, Species.IDE.scientificName(), 0xB9B79C, 0xC8443A);

    public static final Supplier<Item> SPINED_LOACH_SPAWN_EGG = ItemRegistry.spawnEgg("spined_loach_spawn_egg", WildlifeEntities.SPINED_LOACH, Species.SPINED_LOACH.scientificName(), 0xD2B06E,
        0x4A382A);

    public static final Supplier<Item> SUNBLEAK_SPAWN_EGG = ItemRegistry.spawnEgg("sunbleak_spawn_egg", WildlifeEntities.SUNBLEAK, Species.SUNBLEAK.scientificName(), 0xC9D6DC, 0x5E93DC);

    public static final Supplier<Item> SCHNEIDER_SPAWN_EGG = ItemRegistry.spawnEgg("schneider_spawn_egg", WildlifeEntities.SCHNEIDER, Species.SCHNEIDER.scientificName(), 0xA8995C, 0x4A4152);

    public static final Supplier<Item> ALLIS_SHAD_SPAWN_EGG = ItemRegistry.spawnEgg("allis_shad_spawn_egg", WildlifeEntities.ALLIS_SHAD, Species.ALLIS_SHAD.scientificName(), 0xC9D6DC, 0x1E5F70);

    public static final Supplier<Item> GREAT_CRESTED_NEWT_SPAWN_EGG = ItemRegistry.spawnEgg("great_crested_newt_spawn_egg", WildlifeEntities.GREAT_CRESTED_NEWT,
        Species.GREAT_CRESTED_NEWT.scientificName(), 0x4A3A32, 0xFF9E20);

    public static final Supplier<Item> EUROPEAN_FLOUNDER_SPAWN_EGG = ItemRegistry.spawnEgg("european_flounder_spawn_egg", WildlifeEntities.EUROPEAN_FLOUNDER,
        Species.EUROPEAN_FLOUNDER.scientificName(), 0x70654A, 0x3F3828);

    public static final Supplier<Item> EUROPEAN_PILCHARD_SPAWN_EGG = ItemRegistry.spawnEgg("european_pilchard_spawn_egg", WildlifeEntities.EUROPEAN_PILCHARD,
        Species.EUROPEAN_PILCHARD.scientificName(), 0x2A6FA8, 0xE6EFE0);

    public static final Supplier<Item> COMMON_DRAGONET_SPAWN_EGG = ItemRegistry.spawnEgg("common_dragonet_spawn_egg", WildlifeEntities.COMMON_DRAGONET, Species.COMMON_DRAGONET.scientificName(),
        0xC08A4A, 0x5FB4E8);

    public static final Supplier<Item> COMMON_PANDORA_SPAWN_EGG = ItemRegistry.spawnEgg("common_pandora_spawn_egg", WildlifeEntities.COMMON_PANDORA, Species.COMMON_PANDORA.scientificName(), 0xDC8C9C,
        0x34A4FA);

    public static final Supplier<Item> ATLANTIC_STARGAZER_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_stargazer_spawn_egg", WildlifeEntities.ATLANTIC_STARGAZER,
        Species.ATLANTIC_STARGAZER.scientificName(), 0xA08864, 0x54422F);

    public static final Supplier<Item> HARBOUR_PORPOISE_SPAWN_EGG = ItemRegistry.spawnEgg("harbour_porpoise_spawn_egg", WildlifeEntities.HARBOUR_PORPOISE, Species.HARBOUR_PORPOISE.scientificName(),
        0x484D56, 0xC2C6CA);

    public static final Supplier<Item> LARGETOOTH_SAWFISH_SPAWN_EGG = ItemRegistry.spawnEgg("largetooth_sawfish_spawn_egg", WildlifeEntities.LARGETOOTH_SAWFISH,
        Species.LARGETOOTH_SAWFISH.scientificName(), 0x7C6F4A, 0xD9B75E);

    public static final Supplier<Item> SEA_LAMPREY_SPAWN_EGG = ItemRegistry.spawnEgg("sea_lamprey_spawn_egg", WildlifeEntities.SEA_LAMPREY, Species.SEA_LAMPREY.scientificName(), 0x4A3D27, 0xC2A865);

    public static final Supplier<Item> ATLANTIC_HAGFISH_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_hagfish_spawn_egg", WildlifeEntities.ATLANTIC_HAGFISH, Species.ATLANTIC_HAGFISH.scientificName(),
        0x9C7F8C, 0xE8C4BE);

    public static final Supplier<Item> RABBIT_FISH_SPAWN_EGG = ItemRegistry.spawnEgg("rabbit_fish_spawn_egg", WildlifeEntities.RABBIT_FISH, Species.RABBIT_FISH.scientificName(), 0xC9B89A, 0x5F4630);

    public static final Supplier<Item> GIANT_OARFISH_SPAWN_EGG = ItemRegistry.spawnEgg("giant_oarfish_spawn_egg", WildlifeEntities.GIANT_OARFISH, Species.GIANT_OARFISH.scientificName(), 0xC9D3DC,
        0xC4242E);

    public static final Supplier<Item> GOBLIN_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("goblin_shark_spawn_egg", WildlifeEntities.GOBLIN_SHARK, Species.GOBLIN_SHARK.scientificName(), 0xD9A5A0,
        0x8C7F92);

    public static final Supplier<Item> FRILLED_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("frilled_shark_spawn_egg", WildlifeEntities.FRILLED_SHARK, Species.FRILLED_SHARK.scientificName(), 0x54453E,
        0xA85A50);

    public static final Supplier<Item> COMMON_THRESHER_SPAWN_EGG = ItemRegistry.spawnEgg("common_thresher_spawn_egg", WildlifeEntities.COMMON_THRESHER, Species.COMMON_THRESHER.scientificName(),
        0x4B5A73, 0xE4E6E8);

    public static final Supplier<Item> MEGAMOUTH_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("megamouth_shark_spawn_egg", WildlifeEntities.MEGAMOUTH_SHARK, Species.MEGAMOUTH_SHARK.scientificName(),
        0x3A3D45, 0xD8D5D0);

    public static final Supplier<Item> BAIKAL_OILFISH_SPAWN_EGG = ItemRegistry.spawnEgg("baikal_oilfish_spawn_egg", WildlifeEntities.BAIKAL_OILFISH, Species.BAIKAL_OILFISH.scientificName(), 0xF0D9D6,
        0xE3A78C);

    public static final Supplier<Item> LEAFY_SEADRAGON_SPAWN_EGG = ItemRegistry.spawnEgg("leafy_seadragon_spawn_egg", WildlifeEntities.LEAFY_SEADRAGON, Species.LEAFY_SEADRAGON.scientificName(),
        0xC9A53A, 0x7D8A3C);

    public static final Supplier<Item> LIVE_SHARKSUCKER_SPAWN_EGG = ItemRegistry.spawnEgg("live_sharksucker_spawn_egg", WildlifeEntities.LIVE_SHARKSUCKER, Species.LIVE_SHARKSUCKER.scientificName(),
        0x4E5358, 0xE2E4E2);

    public static final Supplier<Item> OPAH_SPAWN_EGG = ItemRegistry.spawnEgg("opah_spawn_egg", WildlifeEntities.OPAH, Species.OPAH.scientificName(), 0x8C8FB5, 0xD8362A);

    public static final Supplier<Item> EUROPEAN_LOBSTER_SPAWN_EGG = ItemRegistry.spawnEgg("european_lobster_spawn_egg", WildlifeEntities.EUROPEAN_LOBSTER, Species.EUROPEAN_LOBSTER.scientificName(),
        0x1F2F52, 0xE0A15A);

    public static final Supplier<Item> EUROPEAN_SPINY_LOBSTER_SPAWN_EGG = ItemRegistry.spawnEgg("european_spiny_lobster_spawn_egg", WildlifeEntities.EUROPEAN_SPINY_LOBSTER,
        Species.EUROPEAN_SPINY_LOBSTER.scientificName(), 0x8A3B2E, 0xF0C85A);

    public static final Supplier<Item> PURPLE_SEA_URCHIN_SPAWN_EGG = ItemRegistry.spawnEgg("purple_sea_urchin_spawn_egg", WildlifeEntities.PURPLE_SEA_URCHIN,
        Species.PURPLE_SEA_URCHIN.scientificName(), 0x4A2A55, 0x8A7A3C);

    public static final Supplier<Item> RED_SEA_URCHIN_SPAWN_EGG = ItemRegistry.spawnEgg("red_sea_urchin_spawn_egg", WildlifeEntities.RED_SEA_URCHIN, Species.RED_SEA_URCHIN.scientificName(), 0x8E1F2D,
        0x3A0F1C);

    public static final Supplier<Item> ANTARCTIC_SEA_URCHIN_SPAWN_EGG = ItemRegistry.spawnEgg("antarctic_sea_urchin_spawn_egg", WildlifeEntities.ANTARCTIC_SEA_URCHIN,
        Species.ANTARCTIC_SEA_URCHIN.scientificName(), 0xA8465A, 0xE8D2CC);

    public static final Supplier<Item> TUBULAR_SEA_CUCUMBER_SPAWN_EGG = ItemRegistry.spawnEgg("tubular_sea_cucumber_spawn_egg", WildlifeEntities.TUBULAR_SEA_CUCUMBER,
        Species.TUBULAR_SEA_CUCUMBER.scientificName(), 0x6B3A2A, 0x3A211C);

    public static final Supplier<Item> CROWN_OF_THORNS_STARFISH_SPAWN_EGG = ItemRegistry.spawnEgg("crown_of_thorns_starfish_spawn_egg", WildlifeEntities.CROWN_OF_THORNS_STARFISH,
        Species.CROWN_OF_THORNS_STARFISH.scientificName(), 0x3B2F5E, 0xC8452F);

    public static final Supplier<Item> ATLANTIC_HORSESHOE_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_horseshoe_crab_spawn_egg", WildlifeEntities.ATLANTIC_HORSESHOE_CRAB,
        Species.ATLANTIC_HORSESHOE_CRAB.scientificName(), 0x5E5A36, 0x2F2C1D);

    public static final Supplier<Item> COMMON_HERMIT_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("common_hermit_crab_spawn_egg", WildlifeEntities.COMMON_HERMIT_CRAB,
        Species.COMMON_HERMIT_CRAB.scientificName(), 0xB5532E, 0xCDB892);

    public static final Supplier<Item> SNOW_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("snow_crab_spawn_egg", WildlifeEntities.SNOW_CRAB, Species.SNOW_CRAB.scientificName(), 0xB8713F, 0xF0DFC0);

    public static final Supplier<Item> GIANT_ISOPOD_SPAWN_EGG = ItemRegistry.spawnEgg("giant_isopod_spawn_egg", WildlifeEntities.GIANT_ISOPOD, Species.GIANT_ISOPOD.scientificName(), 0xB9A9A6,
        0x6E5F68);

    public static final Supplier<Item> GREAT_SCALLOP_SPAWN_EGG = ItemRegistry.spawnEgg("great_scallop_spawn_egg", WildlifeEntities.GREAT_SCALLOP, Species.GREAT_SCALLOP.scientificName(), 0xB5654A,
        0xF2E3CF);

    public static final Supplier<Item> COMMON_CARP_SPAWN_EGG = ItemRegistry.spawnEgg("common_carp_spawn_egg", WildlifeEntities.COMMON_CARP, Species.COMMON_CARP.scientificName(), 0x8A6A2C, 0xC46A2E);

    public static final Supplier<Item> ATLANTIC_BLUE_MARLIN_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_blue_marlin_spawn_egg", WildlifeEntities.ATLANTIC_BLUE_MARLIN,
        Species.ATLANTIC_BLUE_MARLIN.scientificName(), 0x1F3F7A, 0xBFC9D2);

    public static final Supplier<Item> BLOBFISH_SPAWN_EGG = ItemRegistry.spawnEgg("blobfish_spawn_egg", WildlifeEntities.BLOBFISH, Species.BLOBFISH.scientificName(), 0xC9A39A, 0x8E6F6C);

    public static final Supplier<Item> PACIFIC_BARRELEYE_SPAWN_EGG = ItemRegistry.spawnEgg("pacific_barreleye_spawn_egg", WildlifeEntities.PACIFIC_BARRELEYE,
        Species.PACIFIC_BARRELEYE.scientificName(), 0x3B2A22, 0x5FAE4E);

    public static final Supplier<Item> COMMON_SOLE_SPAWN_EGG = ItemRegistry.spawnEgg("common_sole_spawn_egg", WildlifeEntities.COMMON_SOLE, Species.COMMON_SOLE.scientificName(), 0x7A5F42, 0x4A382A);

    public static final Supplier<Item> OCEANIC_WHITETIP_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("oceanic_whitetip_shark_spawn_egg", WildlifeEntities.OCEANIC_WHITETIP_SHARK,
        Species.OCEANIC_WHITETIP_SHARK.scientificName(), 0x7D7466, 0xE8E6DE);

    public static final Supplier<Item> SAND_TIGER_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("sand_tiger_shark_spawn_egg", WildlifeEntities.SAND_TIGER_SHARK, Species.SAND_TIGER_SHARK.scientificName(),
        0x8C8068, 0x6B4F38);

    public static final Supplier<Item> ZEBRA_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("zebra_shark_spawn_egg", WildlifeEntities.ZEBRA_SHARK, Species.ZEBRA_SHARK.scientificName(), 0xD8C48E, 0x4A3A28);

    public static final Supplier<Item> TROPICAL_TWO_WING_FLYINGFISH_SPAWN_EGG = ItemRegistry.spawnEgg("tropical_two_wing_flyingfish_spawn_egg", WildlifeEntities.TROPICAL_TWO_WING_FLYINGFISH,
        Species.TROPICAL_TWO_WING_FLYINGFISH.scientificName(), 0x2A4A7C, 0xD5DEE6);

    public static final Supplier<Item> PILOT_FISH_SPAWN_EGG = ItemRegistry.spawnEgg("pilot_fish_spawn_egg", WildlifeEntities.PILOT_FISH, Species.PILOT_FISH.scientificName(), 0xB9C6D2, 0x1E2A44);

    public static final Supplier<Item> NORTHERN_RED_SNAPPER_SPAWN_EGG = ItemRegistry.spawnEgg("northern_red_snapper_spawn_egg", WildlifeEntities.NORTHERN_RED_SNAPPER,
        Species.NORTHERN_RED_SNAPPER.scientificName(), 0xC8453A, 0xF0C4B8);

    public static final Supplier<Item> COMMON_PLECO_SPAWN_EGG = ItemRegistry.spawnEgg("common_pleco_spawn_egg", WildlifeEntities.COMMON_PLECO, Species.COMMON_PLECO.scientificName(), 0x6B5638,
        0x2E241A);

    public static final Supplier<Item> WEST_INDIAN_MANATEE_SPAWN_EGG = ItemRegistry.spawnEgg("west_indian_manatee_spawn_egg", WildlifeEntities.WEST_INDIAN_MANATEE,
        Species.WEST_INDIAN_MANATEE.scientificName(), 0x7A7468, 0xB3A892);

    public static final Supplier<Item> AMAZON_RIVER_DOLPHIN_SPAWN_EGG = ItemRegistry.spawnEgg("amazon_river_dolphin_spawn_egg", WildlifeEntities.AMAZON_RIVER_DOLPHIN,
        Species.AMAZON_RIVER_DOLPHIN.scientificName(), 0xC98F92, 0x7D7F88);

    public static final Supplier<Item> GANGES_RIVER_DOLPHIN_SPAWN_EGG = ItemRegistry.spawnEgg("ganges_river_dolphin_spawn_egg", WildlifeEntities.GANGES_RIVER_DOLPHIN,
        Species.GANGES_RIVER_DOLPHIN.scientificName(), 0x7B7770, 0xA79A90);

    public static final Supplier<Item> CHINESE_GIANT_SALAMANDER_SPAWN_EGG = ItemRegistry.spawnEgg("chinese_giant_salamander_spawn_egg", WildlifeEntities.CHINESE_GIANT_SALAMANDER,
        Species.CHINESE_GIANT_SALAMANDER.scientificName(), 0x3B332B, 0x83735E);

    public static final Supplier<Item> HELLBENDER_SPAWN_EGG = ItemRegistry.spawnEgg("hellbender_spawn_egg", WildlifeEntities.HELLBENDER, Species.HELLBENDER.scientificName(), 0x6E5A3A, 0x3A2E20);

    public static final Supplier<Item> OLM_SPAWN_EGG = ItemRegistry.spawnEgg("olm_spawn_egg", WildlifeEntities.OLM, Species.OLM.scientificName(), 0xEBCFC4, 0xC23B3B);

    public static final Supplier<Item> CHINESE_SOFTSHELL_TURTLE_SPAWN_EGG = ItemRegistry.spawnEgg("chinese_softshell_turtle_spawn_egg", WildlifeEntities.CHINESE_SOFTSHELL_TURTLE,
        Species.CHINESE_SOFTSHELL_TURTLE.scientificName(), 0x6E6B4C, 0xB9AE85);

    public static final Supplier<Item> AFRICAN_SOFTSHELL_TURTLE_SPAWN_EGG = ItemRegistry.spawnEgg("african_softshell_turtle_spawn_egg", WildlifeEntities.AFRICAN_SOFTSHELL_TURTLE,
        Species.AFRICAN_SOFTSHELL_TURTLE.scientificName(), 0x3F3A2C, 0xD8CFA8);

    public static final Supplier<Item> ALLIGATOR_SNAPPING_TURTLE_SPAWN_EGG = ItemRegistry.spawnEgg("alligator_snapping_turtle_spawn_egg", WildlifeEntities.ALLIGATOR_SNAPPING_TURTLE,
        Species.ALLIGATOR_SNAPPING_TURTLE.scientificName(), 0x3A3226, 0xB76A5C);

    public static final Supplier<Item> PIG_NOSED_TURTLE_SPAWN_EGG = ItemRegistry.spawnEgg("pig_nosed_turtle_spawn_egg", WildlifeEntities.PIG_NOSED_TURTLE, Species.PIG_NOSED_TURTLE.scientificName(),
        0x63665E, 0xE6DCC8);

    public static final Supplier<Item> ARRAU_TURTLE_SPAWN_EGG = ItemRegistry.spawnEgg("arrau_turtle_spawn_egg", WildlifeEntities.ARRAU_TURTLE, Species.ARRAU_TURTLE.scientificName(), 0x55503F,
        0xD9B84A);

    public static final Supplier<Item> CHAMBERED_NAUTILUS_SPAWN_EGG = ItemRegistry.spawnEgg("chambered_nautilus_spawn_egg", WildlifeEntities.CHAMBERED_NAUTILUS,
        Species.CHAMBERED_NAUTILUS.scientificName(), 0xF1E8D8, 0x9C4424);

    public static final Supplier<Item> GIANT_SQUID_SPAWN_EGG = ItemRegistry.spawnEgg("giant_squid_spawn_egg", WildlifeEntities.GIANT_SQUID, Species.GIANT_SQUID.scientificName(), 0x9E3A2C, 0xD9A79A);

    public static final Supplier<Item> HUMBOLDT_SQUID_SPAWN_EGG = ItemRegistry.spawnEgg("humboldt_squid_spawn_egg", WildlifeEntities.HUMBOLDT_SQUID, Species.HUMBOLDT_SQUID.scientificName(), 0x8E2A22,
        0xE0B8A8);

    public static final Supplier<Item> COLOSSAL_SQUID_SPAWN_EGG = ItemRegistry.spawnEgg("colossal_squid_spawn_egg", WildlifeEntities.COLOSSAL_SQUID, Species.COLOSSAL_SQUID.scientificName(), 0xA6483C,
        0xE7C7B4);

    public static final Supplier<Item> LEATHERBACK_TURTLE_SPAWN_EGG = ItemRegistry.spawnEgg("leatherback_turtle_spawn_egg", WildlifeEntities.LEATHERBACK_TURTLE,
        Species.LEATHERBACK_TURTLE.scientificName(), 0x23282E, 0xC9CBC8);

    public static final Supplier<Item> VAMPIRE_SQUID_SPAWN_EGG = ItemRegistry.spawnEgg("vampire_squid_spawn_egg", WildlifeEntities.VAMPIRE_SQUID, Species.VAMPIRE_SQUID.scientificName(), 0x4A1512,
        0x6FB6E8);

    public static final Supplier<Item> DUMBO_OCTOPUS_SPAWN_EGG = ItemRegistry.spawnEgg("dumbo_octopus_spawn_egg", WildlifeEntities.DUMBO_OCTOPUS, Species.DUMBO_OCTOPUS.scientificName(), 0xD8CBD6,
        0x7D5569);

    public static final Supplier<Item> GREATER_ARGONAUT_SPAWN_EGG = ItemRegistry.spawnEgg("greater_argonaut_spawn_egg", WildlifeEntities.GREATER_ARGONAUT, Species.GREATER_ARGONAUT.scientificName(),
        0xF3EDE0, 0xB5533F);

    public static final Supplier<Item> MELON_COMB_JELLY_SPAWN_EGG = ItemRegistry.spawnEgg("melon_comb_jelly_spawn_egg", WildlifeEntities.MELON_COMB_JELLY, Species.MELON_COMB_JELLY.scientificName(),
        0xE8C4CE, 0x7FE0D0);

    public static final Supplier<Item> SEA_ANGEL_SPAWN_EGG = ItemRegistry.spawnEgg("sea_angel_spawn_egg", WildlifeEntities.SEA_ANGEL, Species.SEA_ANGEL.scientificName(), 0xDCE9EE, 0xF08A3C);

    public static final Supplier<Item> BLUE_SEA_DRAGON_SPAWN_EGG = ItemRegistry.spawnEgg("blue_sea_dragon_spawn_egg", WildlifeEntities.BLUE_SEA_DRAGON, Species.BLUE_SEA_DRAGON.scientificName(),
        0x2F5FC4, 0xDDE6EE);

    public static final Supplier<Item> PYROSOME_SPAWN_EGG = ItemRegistry.spawnEgg("pyrosome_spawn_egg", WildlifeEntities.PYROSOME, Species.PYROSOME.scientificName(), 0xE3A9A4, 0x4FE3D2);

    public static final Supplier<Item> YELLOW_BELLIED_SEA_SNAKE_SPAWN_EGG = ItemRegistry.spawnEgg("yellow_bellied_sea_snake_spawn_egg", WildlifeEntities.YELLOW_BELLIED_SEA_SNAKE,
        Species.YELLOW_BELLIED_SEA_SNAKE.scientificName(), 0x1C1C22, 0xE8C832);

    public static final Supplier<Item> YELLOW_LIPPED_SEA_KRAIT_SPAWN_EGG = ItemRegistry.spawnEgg("yellow_lipped_sea_krait_spawn_egg", WildlifeEntities.YELLOW_LIPPED_SEA_KRAIT,
        Species.YELLOW_LIPPED_SEA_KRAIT.scientificName(), 0x9FB4C4, 0x17171C);

    public static final Supplier<Item> STRIPED_EEL_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("striped_eel_catfish_spawn_egg", WildlifeEntities.STRIPED_EEL_CATFISH,
        Species.STRIPED_EEL_CATFISH.scientificName(), 0x3A2A20, 0xEDE3BC);

    public static final Supplier<Item> ASIAN_STINGING_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("asian_stinging_catfish_spawn_egg", WildlifeEntities.ASIAN_STINGING_CATFISH,
        Species.ASIAN_STINGING_CATFISH.scientificName(), 0x3B2226, 0x8A5A4A);

    public static final Supplier<Item> ROUGH_SKINNED_NEWT_SPAWN_EGG = ItemRegistry.spawnEgg("rough_skinned_newt_spawn_egg", WildlifeEntities.ROUGH_SKINNED_NEWT,
        Species.ROUGH_SKINNED_NEWT.scientificName(), 0x5A4028, 0xF0901E);

    public static final Supplier<Item> SILVER_CHEEKED_TOADFISH_SPAWN_EGG = ItemRegistry.spawnEgg("silver_cheeked_toadfish_spawn_egg", WildlifeEntities.SILVER_CHEEKED_TOADFISH,
        Species.SILVER_CHEEKED_TOADFISH.scientificName(), 0x7E8468, 0xDCE4E8);

    public static final Supplier<Item> IRUKANDJI_JELLYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("irukandji_jellyfish_spawn_egg", WildlifeEntities.IRUKANDJI_JELLYFISH,
        Species.IRUKANDJI_JELLYFISH.scientificName(), 0xDDE8EC, 0xC0584A);

    public static final Supplier<Item> PEACOCK_MANTIS_SHRIMP_SPAWN_EGG = ItemRegistry.spawnEgg("peacock_mantis_shrimp_spawn_egg", WildlifeEntities.PEACOCK_MANTIS_SHRIMP,
        Species.PEACOCK_MANTIS_SHRIMP.scientificName(), 0x2F8F5B, 0xE2572B);

    public static final Supplier<Item> SKUNK_CLEANER_SHRIMP_SPAWN_EGG = ItemRegistry.spawnEgg("skunk_cleaner_shrimp_spawn_egg", WildlifeEntities.SKUNK_CLEANER_SHRIMP,
        Species.SKUNK_CLEANER_SHRIMP.scientificName(), 0xC8281E, 0xF4F0E4);

    public static final Supplier<Item> BANDED_CORAL_SHRIMP_SPAWN_EGG = ItemRegistry.spawnEgg("banded_coral_shrimp_spawn_egg", WildlifeEntities.BANDED_CORAL_SHRIMP,
        Species.BANDED_CORAL_SHRIMP.scientificName(), 0xF2EEE6, 0xC4262A);

    public static final Supplier<Item> HARLEQUIN_SHRIMP_SPAWN_EGG = ItemRegistry.spawnEgg("harlequin_shrimp_spawn_egg", WildlifeEntities.HARLEQUIN_SHRIMP, Species.HARLEQUIN_SHRIMP.scientificName(),
        0xF3EDE8, 0xB5578F);

    public static final Supplier<Item> GIANT_TIGER_PRAWN_SPAWN_EGG = ItemRegistry.spawnEgg("giant_tiger_prawn_spawn_egg", WildlifeEntities.GIANT_TIGER_PRAWN,
        Species.GIANT_TIGER_PRAWN.scientificName(), 0x4B4A3C, 0xC9A24E);

    public static final Supplier<Item> BROWN_SHRIMP_SPAWN_EGG = ItemRegistry.spawnEgg("brown_shrimp_spawn_egg", WildlifeEntities.BROWN_SHRIMP, Species.BROWN_SHRIMP.scientificName(), 0x9C8A6A,
        0x5E5140);

    public static final Supplier<Item> NORWAY_LOBSTER_SPAWN_EGG = ItemRegistry.spawnEgg("norway_lobster_spawn_egg", WildlifeEntities.NORWAY_LOBSTER, Species.NORWAY_LOBSTER.scientificName(), 0xE58A55,
        0xF3D3B4);

    public static final Supplier<Item> MEDITERRANEAN_SLIPPER_LOBSTER_SPAWN_EGG = ItemRegistry.spawnEgg("mediterranean_slipper_lobster_spawn_egg", WildlifeEntities.MEDITERRANEAN_SLIPPER_LOBSTER,
        Species.MEDITERRANEAN_SLIPPER_LOBSTER.scientificName(), 0x8A5A3A, 0xD19A5A);

    public static final Supplier<Item> JAPANESE_SPIDER_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("japanese_spider_crab_spawn_egg", WildlifeEntities.JAPANESE_SPIDER_CRAB,
        Species.JAPANESE_SPIDER_CRAB.scientificName(), 0xD9662E, 0xF2DFC0);

    public static final Supplier<Item> RED_KING_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("red_king_crab_spawn_egg", WildlifeEntities.RED_KING_CRAB, Species.RED_KING_CRAB.scientificName(), 0x8E2A2A,
        0xE0B08A);

    public static final Supplier<Item> BLUE_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("blue_crab_spawn_egg", WildlifeEntities.BLUE_CRAB, Species.BLUE_CRAB.scientificName(), 0x5E6B4A, 0x3F78C4);

    public static final Supplier<Item> GIANT_ANTARCTIC_SEA_SPIDER_SPAWN_EGG = ItemRegistry.spawnEgg("giant_antarctic_sea_spider_spawn_egg", WildlifeEntities.GIANT_ANTARCTIC_SEA_SPIDER,
        Species.GIANT_ANTARCTIC_SEA_SPIDER.scientificName(), 0xD8803A, 0x8C3F1E);

    public static final Supplier<Item> GEOGRAPHIC_CONE_SNAIL_SPAWN_EGG = ItemRegistry.spawnEgg("geographic_cone_snail_spawn_egg", WildlifeEntities.GEOGRAPHIC_CONE_SNAIL,
        Species.GEOGRAPHIC_CONE_SNAIL.scientificName(), 0xE3C9B8, 0x7A3B1E);

    public static final Supplier<Item> TRITONS_TRUMPET_SPAWN_EGG = ItemRegistry.spawnEgg("tritons_trumpet_spawn_egg", WildlifeEntities.TRITONS_TRUMPET, Species.TRITONS_TRUMPET.scientificName(),
        0xE8CFA6, 0x5A2D18);

    public static final Supplier<Item> QUEEN_CONCH_SPAWN_EGG = ItemRegistry.spawnEgg("queen_conch_spawn_egg", WildlifeEntities.QUEEN_CONCH, Species.QUEEN_CONCH.scientificName(), 0xD9B78C, 0xF08C8C);

    public static final Supplier<Item> COMMON_WHELK_SPAWN_EGG = ItemRegistry.spawnEgg("common_whelk_spawn_egg", WildlifeEntities.COMMON_WHELK, Species.COMMON_WHELK.scientificName(), 0xB79A6B,
        0xF1EDE0);
    public static final Supplier<Item> ANNULAR_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("annular_seabream_spawn_egg", WildlifeEntities.ANNULAR_SEABREAM, Species.ANNULAR_SEABREAM.scientificName(),
        0xC9C9B0, 0xE6C22E);

    public static final Supplier<Item> BLOTCHED_PICAREL_SPAWN_EGG = ItemRegistry.spawnEgg("blotched_picarel_spawn_egg", WildlifeEntities.BLOTCHED_PICAREL, Species.BLOTCHED_PICAREL.scientificName(),
        0x8FA3AD, 0x2F6FD0);

    public static final Supplier<Item> SAND_STEENBRAS_SPAWN_EGG = ItemRegistry.spawnEgg("sand_steenbras_spawn_egg", WildlifeEntities.SAND_STEENBRAS, Species.SAND_STEENBRAS.scientificName(), 0xD5D8D2,
        0x6B6458);

    public static final Supplier<Item> ZEBRA_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("zebra_seabream_spawn_egg", WildlifeEntities.ZEBRA_SEABREAM, Species.ZEBRA_SEABREAM.scientificName(), 0x3A2E28,
        0xE4DCC8);

    public static final Supplier<Item> RED_PORGY_SPAWN_EGG = ItemRegistry.spawnEgg("red_porgy_spawn_egg", WildlifeEntities.RED_PORGY, Species.RED_PORGY.scientificName(), 0xE0A3A0, 0xF4EDE8);

    public static final Supplier<Item> AXILLARY_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("axillary_seabream_spawn_egg", WildlifeEntities.AXILLARY_SEABREAM,
        Species.AXILLARY_SEABREAM.scientificName(), 0xDDB5AC, 0x3A1F24);

    public static final Supplier<Item> BLACKSPOT_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("blackspot_seabream_spawn_egg", WildlifeEntities.BLACKSPOT_SEABREAM,
        Species.BLACKSPOT_SEABREAM.scientificName(), 0xD98C7E, 0x2A2023);

    public static final Supplier<Item> OCELLATED_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("ocellated_wrasse_spawn_egg", WildlifeEntities.OCELLATED_WRASSE, Species.OCELLATED_WRASSE.scientificName(),
        0xB07A3C, 0x2FA6B8);

    public static final Supplier<Item> FIVE_SPOTTED_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("five_spotted_wrasse_spawn_egg", WildlifeEntities.FIVE_SPOTTED_WRASSE,
        Species.FIVE_SPOTTED_WRASSE.scientificName(), 0x7A8A3E, 0xC25A3A);

    public static final Supplier<Item> GREY_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("grey_wrasse_spawn_egg", WildlifeEntities.GREY_WRASSE, Species.GREY_WRASSE.scientificName(), 0xB5AD94, 0x23242C);

    public static final Supplier<Item> GREEN_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("green_wrasse_spawn_egg", WildlifeEntities.GREEN_WRASSE, Species.GREEN_WRASSE.scientificName(), 0x5FA82E,
        0xE8F2D8);
    public static final Supplier<Item> RED_GREEN_WRASSE_SPAWN_EGG = variantEgg("green_wrasse_spawn_egg", "red", WildlifeEntities.GREEN_WRASSE, Species.GREEN_WRASSE.scientificName(), 0xB5482E,
        0xF2E6DC);

    public static final Supplier<Item> BROWN_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("brown_wrasse_spawn_egg", WildlifeEntities.BROWN_WRASSE, Species.BROWN_WRASSE.scientificName(), 0x4A4A35,
        0x4FA3D8);

    public static final Supplier<Item> PEARLY_RAZORFISH_SPAWN_EGG = ItemRegistry.spawnEgg("pearly_razorfish_spawn_egg", WildlifeEntities.PEARLY_RAZORFISH, Species.PEARLY_RAZORFISH.scientificName(),
        0xE39A86, 0x7FC4D6);

    public static final Supplier<Item> TOMPOT_BLENNY_SPAWN_EGG = ItemRegistry.spawnEgg("tompot_blenny_spawn_egg", WildlifeEntities.TOMPOT_BLENNY, Species.TOMPOT_BLENNY.scientificName(), 0x8A6A50,
        0xE0703A);

    public static final Supplier<Item> SPHINX_BLENNY_SPAWN_EGG = ItemRegistry.spawnEgg("sphinx_blenny_spawn_egg", WildlifeEntities.SPHINX_BLENNY, Species.SPHINX_BLENNY.scientificName(), 0xA08A58,
        0x5AB4E0);

    public static final Supplier<Item> RED_MOUTHED_GOBY_SPAWN_EGG = ItemRegistry.spawnEgg("red_mouthed_goby_spawn_egg", WildlifeEntities.RED_MOUTHED_GOBY, Species.RED_MOUTHED_GOBY.scientificName(),
        0x9A6A58, 0xD02A2A);

    public static final Supplier<Item> GIANT_GOBY_SPAWN_EGG = ItemRegistry.spawnEgg("giant_goby_spawn_egg", WildlifeEntities.GIANT_GOBY, Species.GIANT_GOBY.scientificName(), 0x7A7258, 0x3E3A2C);

    public static final Supplier<Item> INCOGNITO_GOBY_SPAWN_EGG = ItemRegistry.spawnEgg("incognito_goby_spawn_egg", WildlifeEntities.INCOGNITO_GOBY, Species.INCOGNITO_GOBY.scientificName(), 0xC0AA82,
        0x5A4632);

    public static final Supplier<Item> BROADNOSED_PIPEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("broadnosed_pipefish_spawn_egg", WildlifeEntities.BROADNOSED_PIPEFISH,
        Species.BROADNOSED_PIPEFISH.scientificName(), 0x6E8A3C, 0xC8C070);

    public static final Supplier<Item> COMBER_SPAWN_EGG = ItemRegistry.spawnEgg("comber_spawn_egg", WildlifeEntities.COMBER, Species.COMBER.scientificName(), 0xB06A48, 0xF4E8D0);

    public static final Supplier<Item> BLACK_SCORPIONFISH_SPAWN_EGG = ItemRegistry.spawnEgg("black_scorpionfish_spawn_egg", WildlifeEntities.BLACK_SCORPIONFISH,
        Species.BLACK_SCORPIONFISH.scientificName(), 0x5E4632, 0xA89478);

    public static final Supplier<Item> FORKBEARD_SPAWN_EGG = ItemRegistry.spawnEgg("forkbeard_spawn_egg", WildlifeEntities.FORKBEARD, Species.FORKBEARD.scientificName(), 0x6A4434, 0x3A2620);

    public static final Supplier<Item> GREY_TRIGGERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("grey_triggerfish_spawn_egg", WildlifeEntities.GREY_TRIGGERFISH, Species.GREY_TRIGGERFISH.scientificName(),
        0x7E8684, 0x4A5A62);

    public static final Supplier<Item> WRECKFISH_SPAWN_EGG = ItemRegistry.spawnEgg("wreckfish_spawn_egg", WildlifeEntities.WRECKFISH, Species.WRECKFISH.scientificName(), 0x4E5660, 0x8A8E90);

    public static final Supplier<Item> MARBLED_ELECTRIC_RAY_SPAWN_EGG = ItemRegistry.spawnEgg("marbled_electric_ray_spawn_egg", WildlifeEntities.MARBLED_ELECTRIC_RAY,
        Species.MARBLED_ELECTRIC_RAY.scientificName(), 0x6A4A32, 0xB08A60);

    public static final Supplier<Item> COMMON_EAGLE_RAY_SPAWN_EGG = ItemRegistry.spawnEgg("common_eagle_ray_spawn_egg", WildlifeEntities.COMMON_EAGLE_RAY, Species.COMMON_EAGLE_RAY.scientificName(),
        0x6E5A3E, 0xE8E4DA);

    public static final Supplier<Item> FLYING_GURNARD_SPAWN_EGG = ItemRegistry.spawnEgg("flying_gurnard_spawn_egg", WildlifeEntities.FLYING_GURNARD, Species.FLYING_GURNARD.scientificName(), 0x9A6E50,
        0x2E7CE0);

    public static final Supplier<Item> ANGELSHARK_SPAWN_EGG = ItemRegistry.spawnEgg("angelshark_spawn_egg", WildlifeEntities.ANGELSHARK, Species.ANGELSHARK.scientificName(), 0x8A7A5E, 0xD8CCB0);

    public static final Supplier<Item> THICKLIP_GREY_MULLET_SPAWN_EGG = ItemRegistry.spawnEgg("thicklip_grey_mullet_spawn_egg", WildlifeEntities.THICKLIP_GREY_MULLET,
        Species.THICKLIP_GREY_MULLET.scientificName(), 0x6E7E84, 0xD8DEDC);

    public static final Supplier<Item> GOLDEN_GREY_MULLET_SPAWN_EGG = ItemRegistry.spawnEgg("golden_grey_mullet_spawn_egg", WildlifeEntities.GOLDEN_GREY_MULLET,
        Species.GOLDEN_GREY_MULLET.scientificName(), 0x8A9AA0, 0xE8B838);

    public static final Supplier<Item> LEERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("leerfish_spawn_egg", WildlifeEntities.LEERFISH, Species.LEERFISH.scientificName(), 0x7C8C90, 0xE4EAE8);

    public static final Supplier<Item> LITTLE_TUNNY_SPAWN_EGG = ItemRegistry.spawnEgg("little_tunny_spawn_egg", WildlifeEntities.LITTLE_TUNNY, Species.LITTLE_TUNNY.scientificName(), 0x2C5A80,
        0xE6ECEE);

    public static final Supplier<Item> EUROPEAN_STURGEON_SPAWN_EGG = ItemRegistry.spawnEgg("european_sturgeon_spawn_egg", WildlifeEntities.EUROPEAN_STURGEON,
        Species.EUROPEAN_STURGEON.scientificName(), 0x4A4A3C, 0xD9D3BE);

    public static final Supplier<Item> RHONE_STREBER_SPAWN_EGG = ItemRegistry.spawnEgg("rhone_streber_spawn_egg", WildlifeEntities.RHONE_STREBER, Species.RHONE_STREBER.scientificName(), 0x9A8358,
        0x3A2F22);

    public static final Supplier<Item> MEDITERRANEAN_BARBEL_SPAWN_EGG = ItemRegistry.spawnEgg("mediterranean_barbel_spawn_egg", WildlifeEntities.MEDITERRANEAN_BARBEL,
        Species.MEDITERRANEAN_BARBEL.scientificName(), 0x8A7444, 0x3F3420);

    public static final Supplier<Item> SOUFFIA_SPAWN_EGG = ItemRegistry.spawnEgg("souffia_spawn_egg", WildlifeEntities.SOUFFIA, Species.SOUFFIA.scientificName(), 0x6E7468, 0xE08A2C);

    public static final Supplier<Item> FRESHWATER_BLENNY_SPAWN_EGG = ItemRegistry.spawnEgg("freshwater_blenny_spawn_egg", WildlifeEntities.FRESHWATER_BLENNY,
        Species.FRESHWATER_BLENNY.scientificName(), 0x7C6B36, 0x2E2718);

    public static final Supplier<Item> EUROPEAN_BROOK_LAMPREY_SPAWN_EGG = ItemRegistry.spawnEgg("european_brook_lamprey_spawn_egg", WildlifeEntities.EUROPEAN_BROOK_LAMPREY,
        Species.EUROPEAN_BROOK_LAMPREY.scientificName(), 0x5B5B42, 0xCFC49A);

    public static final Supplier<Item> NINESPINE_STICKLEBACK_SPAWN_EGG = ItemRegistry.spawnEgg("ninespine_stickleback_spawn_egg", WildlifeEntities.NINESPINE_STICKLEBACK,
        Species.NINESPINE_STICKLEBACK.scientificName(), 0x6F7348, 0x1F1E1A);

    public static final Supplier<Item> EUROPEAN_SMELT_SPAWN_EGG = ItemRegistry.spawnEgg("european_smelt_spawn_egg", WildlifeEntities.EUROPEAN_SMELT, Species.EUROPEAN_SMELT.scientificName(), 0x9FAE9A,
        0xE4E8EA);

    public static final Supplier<Item> BLACK_BULLHEAD_SPAWN_EGG = ItemRegistry.spawnEgg("black_bullhead_spawn_egg", WildlifeEntities.BLACK_BULLHEAD, Species.BLACK_BULLHEAD.scientificName(), 0x3B3A26,
        0xB59A45);

    public static final Supplier<Item> ROCK_BASS_SPAWN_EGG = ItemRegistry.spawnEgg("rock_bass_spawn_egg", WildlifeEntities.ROCK_BASS, Species.ROCK_BASS.scientificName(), 0x7A6B35, 0xB3201A);

    public static final Supplier<Item> STERLET_SPAWN_EGG = ItemRegistry.spawnEgg("sterlet_spawn_egg", WildlifeEntities.STERLET, Species.STERLET.scientificName(), 0x54503F, 0xE6DFC8);

    public static final Supplier<Item> WESTERN_TUBENOSE_GOBY_SPAWN_EGG = ItemRegistry.spawnEgg("western_tubenose_goby_spawn_egg", WildlifeEntities.WESTERN_TUBENOSE_GOBY,
        Species.WESTERN_TUBENOSE_GOBY.scientificName(), 0x8B7650, 0x40331F);

    public static final Supplier<Item> CORKWING_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("corkwing_wrasse_spawn_egg", WildlifeEntities.CORKWING_WRASSE, Species.CORKWING_WRASSE.scientificName(),
        0x7A5A34, 0x35B5A6);

    public static final Supplier<Item> GOLDSINNY_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("goldsinny_wrasse_spawn_egg", WildlifeEntities.GOLDSINNY_WRASSE, Species.GOLDSINNY_WRASSE.scientificName(),
        0xC07A4A, 0x1E1A1C);

    public static final Supplier<Item> ROCK_COOK_SPAWN_EGG = ItemRegistry.spawnEgg("rock_cook_spawn_egg", WildlifeEntities.ROCK_COOK, Species.ROCK_COOK.scientificName(), 0xB58A4A, 0x5A74C8);

    public static final Supplier<Item> POUTING_SPAWN_EGG = ItemRegistry.spawnEgg("pouting_spawn_egg", WildlifeEntities.POUTING, Species.POUTING.scientificName(), 0xB8825E, 0xEDE3D6);

    public static final Supplier<Item> SAITHE_SPAWN_EGG = ItemRegistry.spawnEgg("saithe_spawn_egg", WildlifeEntities.SAITHE, Species.SAITHE.scientificName(), 0x2C4A48, 0xC9D3D6);

    public static final Supplier<Item> LING_SPAWN_EGG = ItemRegistry.spawnEgg("ling_spawn_egg", WildlifeEntities.LING, Species.LING.scientificName(), 0x7C6A48, 0xE4E0D2);

    public static final Supplier<Item> ROCK_GUNNEL_SPAWN_EGG = ItemRegistry.spawnEgg("rock_gunnel_spawn_egg", WildlifeEntities.ROCK_GUNNEL, Species.ROCK_GUNNEL.scientificName(), 0x8A5A30, 0x1E1814);

    public static final Supplier<Item> SHANNY_SPAWN_EGG = ItemRegistry.spawnEgg("shanny_spawn_egg", WildlifeEntities.SHANNY, Species.SHANNY.scientificName(), 0x6E7038, 0x2C2A1C);

    public static final Supplier<Item> LONG_SPINED_SEA_SCORPION_SPAWN_EGG = ItemRegistry.spawnEgg("long_spined_sea_scorpion_spawn_egg", WildlifeEntities.LONG_SPINED_SEA_SCORPION,
        Species.LONG_SPINED_SEA_SCORPION.scientificName(), 0x7A4430, 0xD8B48C);

    public static final Supplier<Item> MEDITERRANEAN_PARROTFISH_SPAWN_EGG = ItemRegistry.spawnEgg("mediterranean_parrotfish_spawn_egg", WildlifeEntities.MEDITERRANEAN_PARROTFISH,
        Species.MEDITERRANEAN_PARROTFISH.scientificName(), 0xB8392E, 0xE8C23A);

    public static final Supplier<Item> BROWN_COMBER_SPAWN_EGG = ItemRegistry.spawnEgg("brown_comber_spawn_egg", WildlifeEntities.BROWN_COMBER, Species.BROWN_COMBER.scientificName(), 0xB08A62,
        0x2A1E1A);

    public static final Supplier<Item> PEACOCK_BLENNY_SPAWN_EGG = ItemRegistry.spawnEgg("peacock_blenny_spawn_egg", WildlifeEntities.PEACOCK_BLENNY, Species.PEACOCK_BLENNY.scientificName(), 0x9A8A3C,
        0x48B4E0);

    public static final Supplier<Item> RED_BLACK_TRIPLEFIN_SPAWN_EGG = ItemRegistry.spawnEgg("red_black_triplefin_spawn_egg", WildlifeEntities.RED_BLACK_TRIPLEFIN,
        Species.RED_BLACK_TRIPLEFIN.scientificName(), 0xC8281E, 0x1A1416);

    public static final Supplier<Item> BLACK_GOBY_SPAWN_EGG = ItemRegistry.spawnEgg("black_goby_spawn_egg", WildlifeEntities.BLACK_GOBY, Species.BLACK_GOBY.scientificName(), 0x5A4A38, 0x15110E);

    public static final Supplier<Item> LONGSPINE_SNIPEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("longspine_snipefish_spawn_egg", WildlifeEntities.LONGSPINE_SNIPEFISH,
        Species.LONGSPINE_SNIPEFISH.scientificName(), 0xD8705A, 0xF0D8D0);

    public static final Supplier<Item> DERBIO_SPAWN_EGG = ItemRegistry.spawnEgg("derbio_spawn_egg", WildlifeEntities.DERBIO, Species.DERBIO.scientificName(), 0xC8D4DA, 0x26303A);

    public static final Supplier<Item> ATLANTIC_HORSE_MACKEREL_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_horse_mackerel_spawn_egg", WildlifeEntities.ATLANTIC_HORSE_MACKEREL,
        Species.ATLANTIC_HORSE_MACKEREL.scientificName(), 0x4E7A74, 0xD6DCDC);

    public static final Supplier<Item> SHI_DRUM_SPAWN_EGG = ItemRegistry.spawnEgg("shi_drum_spawn_egg", WildlifeEntities.SHI_DRUM, Species.SHI_DRUM.scientificName(), 0xC2AE74, 0x4A5A78);

    public static final Supplier<Item> RED_BANDFISH_SPAWN_EGG = ItemRegistry.spawnEgg("red_bandfish_spawn_egg", WildlifeEntities.RED_BANDFISH, Species.RED_BANDFISH.scientificName(), 0xE8743C,
        0xF6D08A);

    public static final Supplier<Item> NURSEHOUND_SPAWN_EGG = ItemRegistry.spawnEgg("nursehound_spawn_egg", WildlifeEntities.NURSEHOUND, Species.NURSEHOUND.scientificName(), 0xB89A72, 0x3A2A20);

    public static final Supplier<Item> STARRY_SMOOTH_HOUND_SPAWN_EGG = ItemRegistry.spawnEgg("starry_smooth_hound_spawn_egg", WildlifeEntities.STARRY_SMOOTH_HOUND,
        Species.STARRY_SMOOTH_HOUND.scientificName(), 0x8C9298, 0xF2F4F4);

    public static final Supplier<Item> TOPE_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("tope_shark_spawn_egg", WildlifeEntities.TOPE_SHARK, Species.TOPE_SHARK.scientificName(), 0x7E8488, 0xE6E8E6);

    public static final Supplier<Item> BLUNTNOSE_SIXGILL_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("bluntnose_sixgill_shark_spawn_egg", WildlifeEntities.BLUNTNOSE_SIXGILL_SHARK,
        Species.BLUNTNOSE_SIXGILL_SHARK.scientificName(), 0x5A5048, 0x3ED08A);

    public static final Supplier<Item> PORBEAGLE_SPAWN_EGG = ItemRegistry.spawnEgg("porbeagle_spawn_egg", WildlifeEntities.PORBEAGLE, Species.PORBEAGLE.scientificName(), 0x4A5560, 0xF0F2F2);

    public static final Supplier<Item> SMOOTH_HAMMERHEAD_SPAWN_EGG = ItemRegistry.spawnEgg("smooth_hammerhead_spawn_egg", WildlifeEntities.SMOOTH_HAMMERHEAD,
        Species.SMOOTH_HAMMERHEAD.scientificName(), 0x6E7468, 0xE8ECE8);

    public static final Supplier<Item> UNDULATE_RAY_SPAWN_EGG = ItemRegistry.spawnEgg("undulate_ray_spawn_egg", WildlifeEntities.UNDULATE_RAY, Species.UNDULATE_RAY.scientificName(), 0xA88A5C,
        0x3C2C20);

    public static final Supplier<Item> SPINY_BUTTERFLY_RAY_SPAWN_EGG = ItemRegistry.spawnEgg("spiny_butterfly_ray_spawn_egg", WildlifeEntities.SPINY_BUTTERFLY_RAY,
        Species.SPINY_BUTTERFLY_RAY.scientificName(), 0x8A6A4A, 0xD8C4A0);

    public static final Supplier<Item> SPINY_SPIDER_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("spiny_spider_crab_spawn_egg", WildlifeEntities.SPINY_SPIDER_CRAB,
        Species.SPINY_SPIDER_CRAB.scientificName(), 0xB4532F, 0x7D7A45);

    public static final Supplier<Item> VELVET_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("velvet_crab_spawn_egg", WildlifeEntities.VELVET_CRAB, Species.VELVET_CRAB.scientificName(), 0x4E3B2C, 0xC8281E);

    public static final Supplier<Item> WARTY_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("warty_crab_spawn_egg", WildlifeEntities.WARTY_CRAB, Species.WARTY_CRAB.scientificName(), 0x5A3E28, 0xD9B45A);

    public static final Supplier<Item> GREAT_RED_HERMIT_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("great_red_hermit_crab_spawn_egg", WildlifeEntities.GREAT_RED_HERMIT_CRAB,
        Species.GREAT_RED_HERMIT_CRAB.scientificName(), 0xC0241C, 0xD8C39A);

    public static final Supplier<Item> SPINY_SQUAT_LOBSTER_SPAWN_EGG = ItemRegistry.spawnEgg("spiny_squat_lobster_spawn_egg", WildlifeEntities.SPINY_SQUAT_LOBSTER,
        Species.SPINY_SQUAT_LOBSTER.scientificName(), 0xB5451F, 0x2F5BE0);

    public static final Supplier<Item> SPOT_TAIL_MANTIS_SHRIMP_SPAWN_EGG = ItemRegistry.spawnEgg("spot_tail_mantis_shrimp_spawn_egg", WildlifeEntities.SPOT_TAIL_MANTIS_SHRIMP,
        Species.SPOT_TAIL_MANTIS_SHRIMP.scientificName(), 0xD8B794, 0x4A2440);

    public static final Supplier<Item> MUSKY_OCTOPUS_SPAWN_EGG = ItemRegistry.spawnEgg("musky_octopus_spawn_egg", WildlifeEntities.MUSKY_OCTOPUS, Species.MUSKY_OCTOPUS.scientificName(), 0xA58A68,
        0x3A2A20);

    public static final Supplier<Item> ATLANTIC_WHITE_SPOTTED_OCTOPUS_SPAWN_EGG = ItemRegistry.spawnEgg("atlantic_white_spotted_octopus_spawn_egg", WildlifeEntities.ATLANTIC_WHITE_SPOTTED_OCTOPUS,
        Species.ATLANTIC_WHITE_SPOTTED_OCTOPUS.scientificName(), 0xB0341F, 0xF2EADC);

    public static final Supplier<Item> CONVICT_SURGEONFISH_SPAWN_EGG = ItemRegistry.spawnEgg("convict_surgeonfish_spawn_egg", WildlifeEntities.CONVICT_SURGEONFISH,
        Species.CONVICT_SURGEONFISH.scientificName(), 0xF2EFD0, 0x2A2A24);

    public static final Supplier<Item> MOON_WRASSE_SPAWN_EGG = ItemRegistry.spawnEgg("moon_wrasse_spawn_egg", WildlifeEntities.MOON_WRASSE, Species.MOON_WRASSE.scientificName(), 0x3E9A5A, 0xF2D43A);

    public static final Supplier<Item> HUMBUG_DAMSELFISH_SPAWN_EGG = ItemRegistry.spawnEgg("humbug_damselfish_spawn_egg", WildlifeEntities.HUMBUG_DAMSELFISH,
        Species.HUMBUG_DAMSELFISH.scientificName(), 0xF4F4F0, 0x1A1A1C);

    public static final Supplier<Item> REDBELLY_YELLOWTAIL_FUSILIER_SPAWN_EGG = ItemRegistry.spawnEgg("redbelly_yellowtail_fusilier_spawn_egg", WildlifeEntities.REDBELLY_YELLOWTAIL_FUSILIER,
        Species.REDBELLY_YELLOWTAIL_FUSILIER.scientificName(), 0x5C9CC4, 0xF2CC2E);

    public static final Supplier<Item> BIGEYE_TREVALLY_SPAWN_EGG = ItemRegistry.spawnEgg("bigeye_trevally_spawn_egg", WildlifeEntities.BIGEYE_TREVALLY, Species.BIGEYE_TREVALLY.scientificName(),
        0xC8D4D8, 0x5C6A5A);

    public static final Supplier<Item> TITAN_TRIGGERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("titan_triggerfish_spawn_egg", WildlifeEntities.TITAN_TRIGGERFISH,
        Species.TITAN_TRIGGERFISH.scientificName(), 0x6A6A44, 0xD8A848);

    public static final Supplier<Item> SCALLOPED_HAMMERHEAD_SPAWN_EGG = ItemRegistry.spawnEgg("scalloped_hammerhead_spawn_egg", WildlifeEntities.SCALLOPED_HAMMERHEAD,
        Species.SCALLOPED_HAMMERHEAD.scientificName(), 0x8C8A80, 0xE8E8E4);

    public static final Supplier<Item> SILKY_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("silky_shark_spawn_egg", WildlifeEntities.SILKY_SHARK, Species.SILKY_SHARK.scientificName(), 0x6E6A62, 0xE6E6E2);

    public static final Supplier<Item> BLUESPOTTED_MASKRAY_SPAWN_EGG = ItemRegistry.spawnEgg("bluespotted_maskray_spawn_egg", WildlifeEntities.BLUESPOTTED_MASKRAY,
        Species.BLUESPOTTED_MASKRAY.scientificName(), 0x8A6E4A, 0x6FA8D8);

    public static final Supplier<Item> PAINTED_SPINY_LOBSTER_SPAWN_EGG = ItemRegistry.spawnEgg("painted_spiny_lobster_spawn_egg", WildlifeEntities.PAINTED_SPINY_LOBSTER,
        Species.PAINTED_SPINY_LOBSTER.scientificName(), 0x2C6A5A, 0xF0F0E8);

    public static final Supplier<Item> FLOWER_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("flower_crab_spawn_egg", WildlifeEntities.FLOWER_CRAB, Species.FLOWER_CRAB.scientificName(), 0x3E6EB4, 0xC8D0C8);

    public static final Supplier<Item> SPOTTED_JELLY_SPAWN_EGG = ItemRegistry.spawnEgg("spotted_jelly_spawn_egg", WildlifeEntities.SPOTTED_JELLY, Species.SPOTTED_JELLY.scientificName(), 0x8A9AA0,
        0xF4F4EC);

    public static final Supplier<Item> BLUE_STARFISH_SPAWN_EGG = ItemRegistry.spawnEgg("blue_starfish_spawn_egg", WildlifeEntities.BLUE_STARFISH, Species.BLUE_STARFISH.scientificName(), 0x2A5CC8,
        0x6E9AE8);

    public static final Supplier<Item> LONG_SPINED_SEA_URCHIN_SPAWN_EGG = ItemRegistry.spawnEgg("long_spined_sea_urchin_spawn_egg", WildlifeEntities.LONG_SPINED_SEA_URCHIN,
        Species.LONG_SPINED_SEA_URCHIN.scientificName(), 0x16161C, 0xE88A2A);

    public static final Supplier<Item> BIGFIN_REEF_SQUID_SPAWN_EGG = ItemRegistry.spawnEgg("bigfin_reef_squid_spawn_egg", WildlifeEntities.BIGFIN_REEF_SQUID,
        Species.BIGFIN_REEF_SQUID.scientificName(), 0xC89A6A, 0xF0E0C8);

    public static final Supplier<Item> SPECKLED_PEACOCK_BASS_SPAWN_EGG = ItemRegistry.spawnEgg("speckled_peacock_bass_spawn_egg", WildlifeEntities.SPECKLED_PEACOCK_BASS,
        Species.SPECKLED_PEACOCK_BASS.scientificName(), 0x7A8A3A, 0xE87A2A);

    public static final Supplier<Item> PIRAIBA_SPAWN_EGG = ItemRegistry.spawnEgg("piraiba_spawn_egg", WildlifeEntities.PIRAIBA, Species.PIRAIBA.scientificName(), 0x5A6670, 0xD8DCDC);

    public static final Supplier<Item> BLACK_GHOST_KNIFEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("black_ghost_knifefish_spawn_egg", WildlifeEntities.BLACK_GHOST_KNIFEFISH,
        Species.BLACK_GHOST_KNIFEFISH.scientificName(), 0x17161C, 0xF0EEE4);

    public static final Supplier<Item> WHITE_BLOTCHED_RIVER_STINGRAY_SPAWN_EGG = ItemRegistry.spawnEgg("white_blotched_river_stingray_spawn_egg", WildlifeEntities.WHITE_BLOTCHED_RIVER_STINGRAY,
        Species.WHITE_BLOTCHED_RIVER_STINGRAY.scientificName(), 0x16161A, 0xECE6CC);

    public static final Supplier<Item> RUMMY_NOSE_TETRA_SPAWN_EGG = ItemRegistry.spawnEgg("rummy_nose_tetra_spawn_egg", WildlifeEntities.RUMMY_NOSE_TETRA, Species.RUMMY_NOSE_TETRA.scientificName(),
        0xC8D0C0, 0xD82A2A);

    public static final Supplier<Item> SILVER_DOLLAR_SPAWN_EGG = ItemRegistry.spawnEgg("silver_dollar_spawn_egg", WildlifeEntities.SILVER_DOLLAR, Species.SILVER_DOLLAR.scientificName(), 0xD4DADC,
        0xD8562A);

    public static final Supplier<Item> EUROPEAN_SPRAT_SPAWN_EGG = ItemRegistry.spawnEgg("european_sprat_spawn_egg", WildlifeEntities.EUROPEAN_SPRAT, Species.EUROPEAN_SPRAT.scientificName(), 0x5A8088,
        0xE0E6E8);

    public static final Supplier<Item> BLUE_WHITING_SPAWN_EGG = ItemRegistry.spawnEgg("blue_whiting_spawn_egg", WildlifeEntities.BLUE_WHITING, Species.BLUE_WHITING.scientificName(), 0x6A7E98,
        0xE2E6EA);

    public static final Supplier<Item> BAY_ANCHOVY_SPAWN_EGG = ItemRegistry.spawnEgg("bay_anchovy_spawn_egg", WildlifeEntities.BAY_ANCHOVY, Species.BAY_ANCHOVY.scientificName(), 0xB8C4B4, 0xE8ECEC);

    public static final Supplier<Item> JAPANESE_ANCHOVY_SPAWN_EGG = ItemRegistry.spawnEgg("japanese_anchovy_spawn_egg", WildlifeEntities.JAPANESE_ANCHOVY, Species.JAPANESE_ANCHOVY.scientificName(),
        0x3E6478, 0xE0E6EA);

    public static final Supplier<Item> CHUB_MACKEREL_SPAWN_EGG = ItemRegistry.spawnEgg("chub_mackerel_spawn_egg", WildlifeEntities.CHUB_MACKEREL, Species.CHUB_MACKEREL.scientificName(), 0x3A7A78,
        0xE0E4E4);

    public static final Supplier<Item> NOMURAS_JELLYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("nomuras_jellyfish_spawn_egg", WildlifeEntities.NOMURAS_JELLYFISH,
        Species.NOMURAS_JELLYFISH.scientificName(), 0xD8A48C, 0xA8483A);

    public static final Supplier<Item> INDIAN_MACKEREL_SPAWN_EGG = ItemRegistry.spawnEgg("indian_mackerel_spawn_egg", WildlifeEntities.INDIAN_MACKEREL, Species.INDIAN_MACKEREL.scientificName(),
        0x5E8A7A, 0xE4DCA8);

    public static final Supplier<Item> INDIAN_OIL_SARDINE_SPAWN_EGG = ItemRegistry.spawnEgg("indian_oil_sardine_spawn_egg", WildlifeEntities.INDIAN_OIL_SARDINE,
        Species.INDIAN_OIL_SARDINE.scientificName(), 0x4A7C86, 0xE6E4D0);

    public static final Supplier<Item> SILVER_CYPRINID_SPAWN_EGG = ItemRegistry.spawnEgg("silver_cyprinid_spawn_egg", WildlifeEntities.SILVER_CYPRINID, Species.SILVER_CYPRINID.scientificName(),
        0xD8DCD4, 0xE0C24A);

    public static final Supplier<Item> STRIPED_SNAKEHEAD_SPAWN_EGG = ItemRegistry.spawnEgg("striped_snakehead_spawn_egg", WildlifeEntities.STRIPED_SNAKEHEAD,
        Species.STRIPED_SNAKEHEAD.scientificName(), 0x4A4432, 0xD8CDA8);

    public static final Supplier<Item> CLIMBING_PERCH_SPAWN_EGG = ItemRegistry.spawnEgg("climbing_perch_spawn_egg", WildlifeEntities.CLIMBING_PERCH, Species.CLIMBING_PERCH.scientificName(), 0x7A7F52,
        0x2C2E22);

    public static final Supplier<Item> WALKING_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("walking_catfish_spawn_egg", WildlifeEntities.WALKING_CATFISH, Species.WALKING_CATFISH.scientificName(),
        0x5A5650, 0xC8BFA8);

    public static final Supplier<Item> CLOWN_FEATHERBACK_SPAWN_EGG = ItemRegistry.spawnEgg("clown_featherback_spawn_egg", WildlifeEntities.CLOWN_FEATHERBACK,
        Species.CLOWN_FEATHERBACK.scientificName(), 0xB4B4AC, 0x26262A);

    public static final Supplier<Item> ASIAN_AROWANA_SPAWN_EGG = ItemRegistry.spawnEgg("asian_arowana_spawn_egg", WildlifeEntities.ASIAN_AROWANA, Species.ASIAN_AROWANA.scientificName(), 0x8E9A72,
        0xC23A22);
    public static final Supplier<Item> RED_ASIAN_AROWANA_SPAWN_EGG = variantEgg("asian_arowana_spawn_egg", "red", WildlifeEntities.ASIAN_AROWANA, Species.ASIAN_AROWANA.scientificName(), 0xB8402A,
        0xF0B070);

    public static final Supplier<Item> GIANT_BARB_SPAWN_EGG = ItemRegistry.spawnEgg("giant_barb_spawn_egg", WildlifeEntities.GIANT_BARB, Species.GIANT_BARB.scientificName(), 0x4E4A48, 0xB86A50);

    public static final Supplier<Item> IRIDESCENT_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("iridescent_shark_spawn_egg", WildlifeEntities.IRIDESCENT_SHARK, Species.IRIDESCENT_SHARK.scientificName(),
        0x5E6A74, 0xD0D6D8);

    public static final Supplier<Item> KUHLI_LOACH_SPAWN_EGG = ItemRegistry.spawnEgg("kuhli_loach_spawn_egg", WildlifeEntities.KUHLI_LOACH, Species.KUHLI_LOACH.scientificName(), 0xE0A45C, 0x3A241A);

    public static final Supplier<Item> HILSA_SHAD_SPAWN_EGG = ItemRegistry.spawnEgg("hilsa_shad_spawn_egg", WildlifeEntities.HILSA_SHAD, Species.HILSA_SHAD.scientificName(), 0xD8DCDC, 0x6A7A80);

    public static final Supplier<Item> GIANT_RIVER_PRAWN_SPAWN_EGG = ItemRegistry.spawnEgg("giant_river_prawn_spawn_egg", WildlifeEntities.GIANT_RIVER_PRAWN,
        Species.GIANT_RIVER_PRAWN.scientificName(), 0x6A7A6A, 0x2A5AB4);

    public static final Supplier<Item> BIGHEAD_CARP_SPAWN_EGG = ItemRegistry.spawnEgg("bighead_carp_spawn_egg", WildlifeEntities.BIGHEAD_CARP, Species.BIGHEAD_CARP.scientificName(), 0x5C6058,
        0xC8C4A0);

    public static final Supplier<Item> BLACK_CARP_SPAWN_EGG = ItemRegistry.spawnEgg("black_carp_spawn_egg", WildlifeEntities.BLACK_CARP, Species.BLACK_CARP.scientificName(), 0x2E3032, 0x8A8478);

    public static final Supplier<Item> NORTHERN_SNAKEHEAD_SPAWN_EGG = ItemRegistry.spawnEgg("northern_snakehead_spawn_egg", WildlifeEntities.NORTHERN_SNAKEHEAD,
        Species.NORTHERN_SNAKEHEAD.scientificName(), 0x8A7A50, 0x34281A);

    public static final Supplier<Item> PALE_CHUB_SPAWN_EGG = ItemRegistry.spawnEgg("pale_chub_spawn_egg", WildlifeEntities.PALE_CHUB, Species.PALE_CHUB.scientificName(), 0xC4CCC4, 0x3AA0A0);

    public static final Supplier<Item> CHINESE_MITTEN_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("chinese_mitten_crab_spawn_egg", WildlifeEntities.CHINESE_MITTEN_CRAB,
        Species.CHINESE_MITTEN_CRAB.scientificName(), 0x6E6A44, 0x3A2E1E);

    public static final Supplier<Item> CHERRY_SHRIMP_SPAWN_EGG = ItemRegistry.spawnEgg("cherry_shrimp_spawn_egg", WildlifeEntities.CHERRY_SHRIMP, Species.CHERRY_SHRIMP.scientificName(), 0x7A6A50,
        0xC83028);
    public static final Supplier<Item> RED_CHERRY_SHRIMP_SPAWN_EGG = variantEgg("cherry_shrimp_spawn_egg", "red", WildlifeEntities.CHERRY_SHRIMP, Species.CHERRY_SHRIMP.scientificName(), 0xC83028,
        0xF0A090);

    public static final Supplier<Item> DUBOISI_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("duboisi_cichlid_spawn_egg", WildlifeEntities.DUBOISI_CICHLID, Species.DUBOISI_CICHLID.scientificName(),
        0x24304E, 0xE8E4D0);

    public static final Supplier<Item> LIVINGSTONES_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("livingstones_cichlid_spawn_egg", WildlifeEntities.LIVINGSTONES_CICHLID,
        Species.LIVINGSTONES_CICHLID.scientificName(), 0xD8D0B0, 0x4A3A2A);

    public static final Supplier<Item> GOLDEN_JULIE_SPAWN_EGG = ItemRegistry.spawnEgg("golden_julie_spawn_egg", WildlifeEntities.GOLDEN_JULIE, Species.GOLDEN_JULIE.scientificName(), 0xF0C83A,
        0x2A1E14);

    public static final Supplier<Item> RED_ZEBRA_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("red_zebra_cichlid_spawn_egg", WildlifeEntities.RED_ZEBRA_CICHLID,
        Species.RED_ZEBRA_CICHLID.scientificName(), 0xF08A3A, 0xA8C4E0);

    public static final Supplier<Item> FEATHERFIN_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("featherfin_cichlid_spawn_egg", WildlifeEntities.FEATHERFIN_CICHLID,
        Species.FEATHERFIN_CICHLID.scientificName(), 0x3A5AA8, 0xE0C060);

    public static final Supplier<Item> SEMUTUNDU_SPAWN_EGG = ItemRegistry.spawnEgg("semutundu_spawn_egg", WildlifeEntities.SEMUTUNDU, Species.SEMUTUNDU.scientificName(), 0x5A6068, 0xD8D8CC);

    public static final Supplier<Item> LAKE_TANGANYIKA_SARDINE_SPAWN_EGG = ItemRegistry.spawnEgg("lake_tanganyika_sardine_spawn_egg", WildlifeEntities.LAKE_TANGANYIKA_SARDINE,
        Species.LAKE_TANGANYIKA_SARDINE.scientificName(), 0xC8D0D4, 0x5A7A8A);

    public static final Supplier<Item> LAKE_MALAWI_SARDINE_SPAWN_EGG = ItemRegistry.spawnEgg("lake_malawi_sardine_spawn_egg", WildlifeEntities.LAKE_MALAWI_SARDINE,
        Species.LAKE_MALAWI_SARDINE.scientificName(), 0xC4D4DC, 0x3A6A9A);

    public static final Supplier<Item> BANDED_TETRA_SPAWN_EGG = ItemRegistry.spawnEgg("banded_tetra_spawn_egg", WildlifeEntities.BANDED_TETRA, Species.BANDED_TETRA.scientificName(), 0xC4C8B0,
        0xD98A3A);

    public static final Supplier<Item> GREEN_SWORDTAIL_SPAWN_EGG = ItemRegistry.spawnEgg("green_swordtail_spawn_egg", WildlifeEntities.GREEN_SWORDTAIL, Species.GREEN_SWORDTAIL.scientificName(),
        0x8FA85A, 0xE8743A);

    public static final Supplier<Item> PACIFIC_FOUR_EYED_FISH_SPAWN_EGG = ItemRegistry.spawnEgg("pacific_four_eyed_fish_spawn_egg", WildlifeEntities.PACIFIC_FOUR_EYED_FISH,
        Species.PACIFIC_FOUR_EYED_FISH.scientificName(), 0x7E7A5E, 0xE8D9A0);

    public static final Supplier<Item> FIREMOUTH_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("firemouth_cichlid_spawn_egg", WildlifeEntities.FIREMOUTH_CICHLID,
        Species.FIREMOUTH_CICHLID.scientificName(), 0x8A8FA0, 0xD63A1E);

    public static final Supplier<Item> CONVICT_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("convict_cichlid_spawn_egg", WildlifeEntities.CONVICT_CICHLID, Species.CONVICT_CICHLID.scientificName(),
        0x8E9BA6, 0x20242A);

    public static final Supplier<Item> GOLDEN_MIDAS_CICHLID_SPAWN_EGG = variantEgg("midas_cichlid_spawn_egg", "gold", WildlifeEntities.MIDAS_CICHLID, Species.MIDAS_CICHLID.scientificName(), 0xF0A028,
        0xFBE3B0);

    public static final Supplier<Item> MIDAS_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("midas_cichlid_spawn_egg", WildlifeEntities.MIDAS_CICHLID, Species.MIDAS_CICHLID.scientificName(), 0x5E6660,
        0xF0A028);

    public static final Supplier<Item> JAGUAR_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("jaguar_cichlid_spawn_egg", WildlifeEntities.JAGUAR_CICHLID, Species.JAGUAR_CICHLID.scientificName(), 0xB8A860,
        0x2A2622);

    public static final Supplier<Item> TROPICAL_GAR_SPAWN_EGG = ItemRegistry.spawnEgg("tropical_gar_spawn_egg", WildlifeEntities.TROPICAL_GAR, Species.TROPICAL_GAR.scientificName(), 0x6E7048,
        0xCFC79A);

    public static final Supplier<Item> MACHACA_SPAWN_EGG = ItemRegistry.spawnEgg("machaca_spawn_egg", WildlifeEntities.MACHACA, Species.MACHACA.scientificName(), 0xB9C0B4, 0xC25A34);

    public static final Supplier<Item> CENTRAL_AMERICAN_RIVER_TURTLE_SPAWN_EGG = ItemRegistry.spawnEgg("central_american_river_turtle_spawn_egg", WildlifeEntities.CENTRAL_AMERICAN_RIVER_TURTLE,
        Species.CENTRAL_AMERICAN_RIVER_TURTLE.scientificName(), 0x4E5242, 0xC9B27A);

    public static final Supplier<Item> MEXICAN_BLIND_BROTULA_SPAWN_EGG = ItemRegistry.spawnEgg("mexican_blind_brotula_spawn_egg", WildlifeEntities.MEXICAN_BLIND_BROTULA,
        Species.MEXICAN_BLIND_BROTULA.scientificName(), 0xEBCFC4, 0xD9A79B);

    public static final Supplier<Item> CUBAN_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("cuban_cichlid_spawn_egg", WildlifeEntities.CUBAN_CICHLID, Species.CUBAN_CICHLID.scientificName(), 0xD8D2BE,
        0x26241F);

    public static final Supplier<Item> SIRAJO_GOBY_SPAWN_EGG = ItemRegistry.spawnEgg("sirajo_goby_spawn_egg", WildlifeEntities.SIRAJO_GOBY, Species.SIRAJO_GOBY.scientificName(), 0x8A7A58, 0xE08A2E);

    public static final Supplier<Item> SOUTHERN_PLATYFISH_SPAWN_EGG = ItemRegistry.spawnEgg("southern_platyfish_spawn_egg", WildlifeEntities.SOUTHERN_PLATYFISH,
        Species.SOUTHERN_PLATYFISH.scientificName(), 0x9AA070, 0x3A3F38);

    public static final Supplier<Item> WOLF_CICHLID_SPAWN_EGG = ItemRegistry.spawnEgg("wolf_cichlid_spawn_egg", WildlifeEntities.WOLF_CICHLID, Species.WOLF_CICHLID.scientificName(), 0x7E8790,
        0xD9B13A);

    public static final Supplier<Item> CUBAN_GAR_SPAWN_EGG = ItemRegistry.spawnEgg("cuban_gar_spawn_egg", WildlifeEntities.CUBAN_GAR, Species.CUBAN_GAR.scientificName(), 0x5C5F45, 0xB9B08C);

    public static final Supplier<Item> FILESPINE_CHULIN_SPAWN_EGG = ItemRegistry.spawnEgg("filespine_chulin_spawn_egg", WildlifeEntities.FILESPINE_CHULIN, Species.FILESPINE_CHULIN.scientificName(),
        0x5E5244, 0xA8987C);

    public static final Supplier<Item> CORVINA_DRUM_SPAWN_EGG = ItemRegistry.spawnEgg("corvina_drum_spawn_egg", WildlifeEntities.CORVINA_DRUM, Species.CORVINA_DRUM.scientificName(), 0xA9A79A,
        0xC79A3A);

    public static final Supplier<Item> ARGENTINE_HAKE_SPAWN_EGG = ItemRegistry.spawnEgg("argentine_hake_spawn_egg", WildlifeEntities.ARGENTINE_HAKE, Species.ARGENTINE_HAKE.scientificName(), 0xAEB2B4,
        0x6E6656);

    public static final Supplier<Item> FUEGIAN_SPRAT_SPAWN_EGG = ItemRegistry.spawnEgg("fuegian_sprat_spawn_egg", WildlifeEntities.FUEGIAN_SPRAT, Species.FUEGIAN_SPRAT.scientificName(), 0xB8C6CE,
        0x3E6478);

    public static final Supplier<Item> PLOWNOSE_CHIMAERA_SPAWN_EGG = ItemRegistry.spawnEgg("plownose_chimaera_spawn_egg", WildlifeEntities.PLOWNOSE_CHIMAERA,
        Species.PLOWNOSE_CHIMAERA.scientificName(), 0xC9CCC6, 0x5E5A48);

    public static final Supplier<Item> CHILEAN_CLINGFISH_SPAWN_EGG = ItemRegistry.spawnEgg("chilean_clingfish_spawn_egg", WildlifeEntities.CHILEAN_CLINGFISH,
        Species.CHILEAN_CLINGFISH.scientificName(), 0x8A5A3C, 0xC9A878);

    public static final Supplier<Item> COMMERSONS_DOLPHIN_SPAWN_EGG = ItemRegistry.spawnEgg("commersons_dolphin_spawn_egg", WildlifeEntities.COMMERSONS_DOLPHIN,
        Species.COMMERSONS_DOLPHIN.scientificName(), 0xF0F2F2, 0x16181C);

    public static final Supplier<Item> SOUTHERN_KING_CRAB_SPAWN_EGG = ItemRegistry.spawnEgg("southern_king_crab_spawn_egg", WildlifeEntities.SOUTHERN_KING_CRAB,
        Species.SOUTHERN_KING_CRAB.scientificName(), 0xB8402E, 0xE8B08A);

    public static final Supplier<Item> JUAN_FERNANDEZ_LOBSTER_SPAWN_EGG = ItemRegistry.spawnEgg("juan_fernandez_lobster_spawn_egg", WildlifeEntities.JUAN_FERNANDEZ_LOBSTER,
        Species.JUAN_FERNANDEZ_LOBSTER.scientificName(), 0x9A3E2A, 0xE0A070);

    public static final Supplier<Item> RED_CUSK_EEL_SPAWN_EGG = ItemRegistry.spawnEgg("red_cusk_eel_spawn_egg", WildlifeEntities.RED_CUSK_EEL, Species.RED_CUSK_EEL.scientificName(), 0x8A3424,
        0xD9704A);

    public static final Supplier<Item> CHILEAN_ABALONE_SPAWN_EGG = ItemRegistry.spawnEgg("chilean_abalone_spawn_egg", WildlifeEntities.CHILEAN_ABALONE, Species.CHILEAN_ABALONE.scientificName(),
        0x7A7468, 0xC9B4A8);

    public static final Supplier<Item> PATAGONIAN_BLENNIE_SPAWN_EGG = ItemRegistry.spawnEgg("patagonian_blennie_spawn_egg", WildlifeEntities.PATAGONIAN_BLENNIE,
        Species.PATAGONIAN_BLENNIE.scientificName(), 0x8C8E7C, 0xC9C4A6);

    public static final Supplier<Item> REDSPOTTED_CATSHARK_SPAWN_EGG = ItemRegistry.spawnEgg("redspotted_catshark_spawn_egg", WildlifeEntities.REDSPOTTED_CATSHARK,
        Species.REDSPOTTED_CATSHARK.scientificName(), 0x7A5E48, 0xD0A890);

    public static final Supplier<Item> HELIANTHUS_SUN_STAR_SPAWN_EGG = ItemRegistry.spawnEgg("helianthus_sun_star_spawn_egg", WildlifeEntities.HELIANTHUS_SUN_STAR,
        Species.HELIANTHUS_SUN_STAR.scientificName(), 0x7A5A3A, 0xD8B070);

    public static final Supplier<Item> GLASS_CATFISH_SPAWN_EGG = ItemRegistry.spawnEgg("glass_catfish_spawn_egg", WildlifeEntities.GLASS_CATFISH, Species.GLASS_CATFISH.scientificName(), 0xD9E4E2,
        0x7A8A90);

    public static final Supplier<Item> RED_TAILED_BLACK_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("red_tailed_black_shark_spawn_egg", WildlifeEntities.RED_TAILED_BLACK_SHARK,
        Species.RED_TAILED_BLACK_SHARK.scientificName(), 0x1C1A1E, 0xE0341E);

    public static final Supplier<Item> FIRE_EEL_SPAWN_EGG = ItemRegistry.spawnEgg("fire_eel_spawn_egg", WildlifeEntities.FIRE_EEL, Species.FIRE_EEL.scientificName(), 0x3A2A24, 0xE2482A);

    public static final Supplier<Item> RETICULATED_HILLSTREAM_LOACH_SPAWN_EGG = ItemRegistry.spawnEgg("reticulated_hillstream_loach_spawn_egg", WildlifeEntities.RETICULATED_HILLSTREAM_LOACH,
        Species.RETICULATED_HILLSTREAM_LOACH.scientificName(), 0xD8C87A, 0x2E2A20);

    public static final Supplier<Item> WATERFALL_CLIMBING_CAVE_FISH_SPAWN_EGG = ItemRegistry.spawnEgg("waterfall_climbing_cave_fish_spawn_egg", WildlifeEntities.WATERFALL_CLIMBING_CAVE_FISH,
        Species.WATERFALL_CLIMBING_CAVE_FISH.scientificName(), 0xF0D2CC, 0xD8958C);

    public static final Supplier<Item> LAKE_TAAL_SNAKE_SPAWN_EGG = ItemRegistry.spawnEgg("lake_taal_snake_spawn_egg", WildlifeEntities.LAKE_TAAL_SNAKE, Species.LAKE_TAAL_SNAKE.scientificName(),
        0x26282C, 0xD8D4B8);

    public static final Supplier<Item> SAWBWA_BARB_SPAWN_EGG = ItemRegistry.spawnEgg("sawbwa_barb_spawn_egg", WildlifeEntities.SAWBWA_BARB, Species.SAWBWA_BARB.scientificName(), 0x9CB8D0, 0xE23A22);

    public static final Supplier<Item> FRESHWATER_SARDINELLA_SPAWN_EGG = ItemRegistry.spawnEgg("freshwater_sardinella_spawn_egg", WildlifeEntities.FRESHWATER_SARDINELLA,
        Species.FRESHWATER_SARDINELLA.scientificName(), 0xC6D0D4, 0x4E6A70);

    public static final Supplier<Item> SIAMESE_TIGERFISH_SPAWN_EGG = ItemRegistry.spawnEgg("siamese_tigerfish_spawn_egg", WildlifeEntities.SIAMESE_TIGERFISH,
        Species.SIAMESE_TIGERFISH.scientificName(), 0xD9A53A, 0x1E1A16);

    public static final Supplier<Item> KISSING_GOURAMI_SPAWN_EGG = ItemRegistry.spawnEgg("kissing_gourami_spawn_egg", WildlifeEntities.KISSING_GOURAMI, Species.KISSING_GOURAMI.scientificName(),
        0xB4BC96, 0x6A6E50);

    public static final Supplier<Item> TINFOIL_BARB_SPAWN_EGG = ItemRegistry.spawnEgg("tinfoil_barb_spawn_egg", WildlifeEntities.TINFOIL_BARB, Species.TINFOIL_BARB.scientificName(), 0xD8DCD6,
        0xE24A26);

    public static final Supplier<Item> MALDIVE_ANEMONEFISH_SPAWN_EGG = ItemRegistry.spawnEgg("maldive_anemonefish_spawn_egg", WildlifeEntities.MALDIVE_ANEMONEFISH,
        Species.MALDIVE_ANEMONEFISH.scientificName(), 0xE08A4A, 0x1E1A1A);

    public static final Supplier<Item> YELLOWBACK_FUSILIER_SPAWN_EGG = ItemRegistry.spawnEgg("yellowback_fusilier_spawn_egg", WildlifeEntities.YELLOWBACK_FUSILIER,
        Species.YELLOWBACK_FUSILIER.scientificName(), 0x5AA0D8, 0xF0D02A);

    public static final Supplier<Item> QUEEN_CORIS_SPAWN_EGG = ItemRegistry.spawnEgg("queen_coris_spawn_egg", WildlifeEntities.QUEEN_CORIS, Species.QUEEN_CORIS.scientificName(), 0x4A5A6A, 0xE0702A);

    public static final Supplier<Item> INDIAN_OCEAN_HUMPBACK_DOLPHIN_SPAWN_EGG = ItemRegistry.spawnEgg("indian_ocean_humpback_dolphin_spawn_egg", WildlifeEntities.INDIAN_OCEAN_HUMPBACK_DOLPHIN,
        Species.INDIAN_OCEAN_HUMPBACK_DOLPHIN.scientificName(), 0x6E7680, 0xA8AEB4);

    public static final Supplier<Item> PUFFADDER_SHYSHARK_SPAWN_EGG = ItemRegistry.spawnEgg("puffadder_shyshark_spawn_egg", WildlifeEntities.PUFFADDER_SHYSHARK,
        Species.PUFFADDER_SHYSHARK.scientificName(), 0xB87A3E, 0xF0E4C8);

    public static final Supplier<Item> ROMAN_SEABREAM_SPAWN_EGG = ItemRegistry.spawnEgg("roman_seabream_spawn_egg", WildlifeEntities.ROMAN_SEABREAM, Species.ROMAN_SEABREAM.scientificName(), 0xD8502A,
        0xF4EDE6);

    public static final Supplier<Item> RED_STEENBRAS_SPAWN_EGG = ItemRegistry.spawnEgg("red_steenbras_spawn_egg", WildlifeEntities.RED_STEENBRAS, Species.RED_STEENBRAS.scientificName(), 0xB0482E,
        0xE0B050);

    public static final Supplier<Item> GEM_TANG_SPAWN_EGG = ItemRegistry.spawnEgg("gem_tang_spawn_egg", WildlifeEntities.GEM_TANG, Species.GEM_TANG.scientificName(), 0x22262E, 0xE8E8D8);

    public static final Supplier<Item> SHORT_TAIL_NURSE_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("short_tail_nurse_shark_spawn_egg", WildlifeEntities.SHORT_TAIL_NURSE_SHARK,
        Species.SHORT_TAIL_NURSE_SHARK.scientificName(), 0x6A5446, 0xA08A78);

    public static final Supplier<Item> KNYSNA_SEAHORSE_SPAWN_EGG = ItemRegistry.spawnEgg("knysna_seahorse_spawn_egg", WildlifeEntities.KNYSNA_SEAHORSE, Species.KNYSNA_SEAHORSE.scientificName(),
        0x7A7048, 0xB8AC78);

    public static final Supplier<Item> PYJAMA_SHARK_SPAWN_EGG = ItemRegistry.spawnEgg("pyjama_shark_spawn_egg", WildlifeEntities.PYJAMA_SHARK, Species.PYJAMA_SHARK.scientificName(), 0xA8A298,
        0x2A2624);

    public static final Supplier<Item> RAW_FISH_FILLET = ItemRegistry.item("raw_fish_fillet", () -> new Item.Properties().food(Foods.COD));
    public static final Supplier<Item> COOKED_FISH_FILLET = ItemRegistry.item("cooked_fish_fillet", () -> new Item.Properties().food(Foods.COOKED_COD));
    public static final Supplier<Item> RAW_OCTOPUS_ARM = ItemRegistry.item("raw_octopus_arm", () -> new Item.Properties().food(Foods.COD));
    public static final Supplier<Item> COOKED_OCTOPUS_ARM = ItemRegistry.item("cooked_octopus_arm", () -> new Item.Properties().food(Foods.COOKED_COD));

    /** Dead fish and living ones in a bucket. Every species has both, under its own id and {@code <id>_bucket}. */
    private static final Map<WildSpecies, Supplier<Item>> FISH = forEverySpecies(
        species -> ItemRegistry.item(species.id(), Item.Properties::new, (stack, lines) -> FishStacks.describe(species, stack, lines)));
    private static final Map<WildSpecies, Supplier<Item>> BUCKETS = forEverySpecies(
        species -> ItemRegistry.fishBucket(species.id() + "_bucket", species.type(), (stack, lines) -> FishStacks.describeBucket(species, stack, lines)));

    public static final Supplier<Item> FIELD_GUIDE = ItemRegistry.custom("field_guide", FieldGuideItem::new);

    public static final Supplier<Item> DIVING_TANK = ItemRegistry.custom("diving_tank", DivingTankItem::new);
    public static final Supplier<Item> DIVING_MASK = ItemRegistry.custom("diving_mask", DivingMaskItem::new);
    public static final Supplier<Item> DIVING_FINS = ItemRegistry.custom("diving_fins", DivingFinsItem::new);
    public static final Supplier<Item> HAND_PUMP = ItemRegistry.custom("hand_pump", HandPumpItem::new);

    public static final Supplier<Item> DARK_AQUARIUM = ItemRegistry.block("dark_aquarium", WildlifeBlocks.DARK_AQUARIUM, (stack, lines) ->
    {
    });
    public static final Supplier<Item> WOODEN_AQUARIUM = ItemRegistry.block("wooden_aquarium", WildlifeBlocks.WOODEN_AQUARIUM, (stack, lines) ->
    {
    });
    public static final Supplier<Item> SMALL_DARK_AQUARIUM = ItemRegistry.block("small_dark_aquarium", WildlifeBlocks.SMALL_DARK_AQUARIUM, WildlifeItems::describeSmall);
    public static final Supplier<Item> SMALL_WOODEN_AQUARIUM = ItemRegistry.block("small_wooden_aquarium", WildlifeBlocks.SMALL_WOODEN_AQUARIUM, WildlifeItems::describeSmall);
    public static final Supplier<Item> AQUARIUM_HATCH = ItemRegistry.item("aquarium_hatch", Item.Properties::new, (stack, lines) -> lines.add(hint("aquarium_hatch")));

    private WildlifeItems()
    {}

    /** Loads this class, which queues the registrations above. */
    public static void initialize()
    {}

    /** Gives one of this colour. Its name follows from that of the usual egg, see {@link #spawnEgg(WildSpecies, ColourVariant)}. */
    private static Supplier<Item> variantEgg(String usualEgg, String variant, Supplier<? extends EntityType<? extends Mob>> type, String scientificName, int background, int spots)
    {
        CompoundTag traits = new CompoundTag();
        traits.putString(WildAnimal.VARIANT_TAG, variant);
        return ItemRegistry.spawnEgg(usualEgg + "_" + variant, type, scientificName, background, spots, traits);
    }

    private static Map<WildSpecies, Supplier<Item>> forEverySpecies(Function<WildSpecies, Supplier<Item>> registration)
    {
        Map<WildSpecies, Supplier<Item>> items = new LinkedHashMap<>();
        WildlifeEntities.species().forEach(species -> items.put(species, registration.apply(species)));
        return items;
    }

    public static Item fish(WildSpecies species)
    {
        return FISH.get(species).get();
    }

    public static Item bucket(WildSpecies species)
    {
        return BUCKETS.get(species).get();
    }

    /** The egg from which one of this colour comes, or of the usual colour for null. */
    public static Item spawnEgg(WildSpecies species, @Nullable ColourVariant variant)
    {
        return BuiltInRegistries.ITEM.get(WaterWildlife.id(species.id() + "_spawn_egg" + (variant == null ? "" : "_" + variant.name())));
    }

    /** The species of a dead fish, or null if this is something else. */
    @Nullable
    public static WildSpecies speciesOf(ItemStack stack)
    {
        return FISH.entrySet().stream().filter(entry -> stack.is(entry.getValue().get())).map(Map.Entry::getKey).findFirst().orElse(null);
    }

    /** What one of this species is cut into. */
    public static Item rawMeat(WildSpecies species)
    {
        return (species.biology().body() == BodyPlan.OCTOPUS ? RAW_OCTOPUS_ARM : RAW_FISH_FILLET).get();
    }

    static List<ItemStack> spawnEggStacks()
    {
        return spawnEggs().stream().map(egg -> egg.get().getDefaultInstance()).toList();
    }

    static List<ItemStack> bucketStacks()
    {
        return BUCKETS.values().stream().map(bucket -> new ItemStack(bucket.get())).toList();
    }

    /** The field guide, what fish are cut into, and one dead animal of each species in its usual length. */
    static List<ItemStack> catchStacks()
    {
        List<ItemStack> stacks = Stream.of(FIELD_GUIDE, DIVING_MASK, DIVING_FINS, HAND_PUMP, RAW_FISH_FILLET, COOKED_FISH_FILLET, RAW_OCTOPUS_ARM, COOKED_OCTOPUS_ARM)
            .map(item -> new ItemStack(item.get())).collect(Collectors.toCollection(ArrayList::new));
        stacks.add(1, DivingTankItem.filled(new ItemStack(DIVING_TANK.get())));
        FISH.keySet().stream().filter(species -> !species.biology().isSpared()).forEach(species -> stacks.add(FishStacks.of(species, species.biology().typicalLength())));
        return stacks;
    }

    private static void describeSmall(ItemStack stack, List<Component> lines)
    {
        lines.add(hint("small_aquarium"));
        CubeEntity.describe(stack, lines);
    }

    private static Component hint(String name)
    {
        return Component.translatable("tooltip.waterwildlife." + name).withStyle(ChatFormatting.DARK_GRAY);
    }

    static List<ItemStack> aquariumStacks()
    {
        return Stream.of(DARK_AQUARIUM, WOODEN_AQUARIUM, AQUARIUM_HATCH, SMALL_DARK_AQUARIUM, SMALL_WOODEN_AQUARIUM).map(item -> new ItemStack(item.get())).toList();
    }

    /** Dispensers empty our buckets as they empty vanilla's. Runs once all items exist. */
    public static void registerDispenserBehaviour()
    {
        BUCKETS.values().forEach(bucket -> DispenserBlock.registerBehavior(bucket.get(), DispenserBlock.DISPENSER_REGISTRY.get(Items.COD_BUCKET)));
    }

    public static List<Supplier<Item>> spawnEggs()
    {
        return List.of(EUROPEAN_PERCH_SPAWN_EGG, SADDLED_SEABREAM_SPAWN_EGG, TWO_BANDED_SEABREAM_SPAWN_EGG, NORTHERN_PIKE_SPAWN_EGG, COMMON_ROACH_SPAWN_EGG, MEDITERRANEAN_DAMSELFISH_SPAWN_EGG,
            MEDITERRANEAN_RAINBOW_WRASSE_SPAWN_EGG, SALEMA_SPAWN_EGG, DUSKY_GROUPER_SPAWN_EGG, YELLOWMOUTH_BARRACUDA_SPAWN_EGG, RED_SCORPIONFISH_SPAWN_EGG, MEDITERRANEAN_MORAY_SPAWN_EGG,
            COMMON_OCTOPUS_SPAWN_EGG, ORNATE_WRASSE_SPAWN_EGG, PAINTED_COMBER_SPAWN_EGG, STRIPED_RED_MULLET_SPAWN_EGG, SWALLOWTAIL_SEAPERCH_SPAWN_EGG, OCELLARIS_CLOWNFISH_SPAWN_EGG,
            REGAL_BLUE_TANG_SPAWN_EGG, MOORISH_IDOL_SPAWN_EGG, EMPEROR_ANGELFISH_SPAWN_EGG, BULLETHEAD_PARROTFISH_SPAWN_EGG, RED_LIONFISH_SPAWN_EGG, LARGEMOUTH_BASS_SPAWN_EGG, PUMPKINSEED_SPAWN_EGG,
            CHANNEL_CATFISH_SPAWN_EGG, RAINBOW_TROUT_SPAWN_EGG, LONGNOSE_GAR_SPAWN_EGG, GOLDEN_SHINER_SPAWN_EGG, NEON_TETRA_SPAWN_EGG, FRESHWATER_ANGELFISH_SPAWN_EGG, RED_BELLIED_PIRANHA_SPAWN_EGG,
            TAMBAQUI_SPAWN_EGG, REDTAIL_CATFISH_SPAWN_EGG, ARAPAIMA_SPAWN_EGG, ATLANTIC_MACKEREL_SPAWN_EGG, ATLANTIC_HERRING_SPAWN_EGG, HADDOCK_SPAWN_EGG, CUCKOO_WRASSE_SPAWN_EGG,
            EUROPEAN_SEABASS_SPAWN_EGG, POLLACK_SPAWN_EGG, SEA_GOLDIE_SPAWN_EGG, POWDER_BLUE_TANG_SPAWN_EGG, COMMON_BLUESTRIPE_SNAPPER_SPAWN_EGG, ORIENTAL_SWEETLIPS_SPAWN_EGG, CORAL_HIND_SPAWN_EGG,
            DASH_AND_DOT_GOATFISH_SPAWN_EGG, GARIBALDI_SPAWN_EGG, CALIFORNIA_SHEEPHEAD_SPAWN_EGG, COPPER_ROCKFISH_SPAWN_EGG, LINGCOD_SPAWN_EGG, YELLOWFIN_TUNA_SPAWN_EGG, AYU_SPAWN_EGG,
            POND_LOACH_SPAWN_EGG, AMUR_CARP_SPAWN_EGG, CHINESE_PERCH_SPAWN_EGG, ZEBRAFISH_SPAWN_EGG, GOLDEN_MAHSEER_SPAWN_EGG, BROWN_TROUT_SPAWN_EGG, GUDGEON_SPAWN_EGG, TENCH_SPAWN_EGG,
            COMMON_BREAM_SPAWN_EGG, ZANDER_SPAWN_EGG, WELS_CATFISH_SPAWN_EGG, NILE_TILAPIA_SPAWN_EGG, AFRICAN_TIGERFISH_SPAWN_EGG, NILE_PERCH_SPAWN_EGG, AFRICAN_SHARPTOOTH_CATFISH_SPAWN_EGG,
            AFRICAN_JEWELFISH_SPAWN_EGG, ELEPHANTNOSE_FISH_SPAWN_EGG, RED_SEA_CLOWNFISH_SPAWN_EGG, BLUECHEEK_BUTTERFLYFISH_SPAWN_EGG, SOHAL_SURGEONFISH_SPAWN_EGG,
            RED_SEA_PICASSO_TRIGGERFISH_SPAWN_EGG, KLUNZINGERS_WRASSE_SPAWN_EGG, INDIAN_OCEAN_CROCODILEFISH_SPAWN_EGG, EUROPEAN_PLAICE_SPAWN_EGG, SMALL_SPOTTED_CATSHARK_SPAWN_EGG,
            ATLANTIC_WOLFFISH_SPAWN_EGG, GARFISH_SPAWN_EGG, LUMPFISH_SPAWN_EGG, LESSER_SAND_EEL_SPAWN_EGG, MURRAY_COD_SPAWN_EGG, GOLDEN_PERCH_SPAWN_EGG, MURRAY_RIVER_RAINBOWFISH_SPAWN_EGG,
            AUSTRALIAN_LUNGFISH_SPAWN_EGG, EEL_TAILED_CATFISH_SPAWN_EGG, BARRAMUNDI_SPAWN_EGG, BROOK_TROUT_SPAWN_EGG, TOPMOUTH_GUDGEON_SPAWN_EGG, LAKE_CONSTANCE_WHITEFISH_SPAWN_EGG,
            EUROPEAN_CHUB_SPAWN_EGG, COMMON_DACE_SPAWN_EGG, RUFFE_SPAWN_EGG, COMMON_RUDD_SPAWN_EGG, LAKE_CHAR_SPAWN_EGG, HUMPHEAD_WRASSE_SPAWN_EGG, GIANT_TREVALLY_SPAWN_EGG,
            LONGSPINE_PORCUPINEFISH_SPAWN_EGG, RIBBON_EEL_SPAWN_EGG, MAHI_MAHI_SPAWN_EGG, SPOTTED_GARDEN_EEL_SPAWN_EGG, GUPPY_SPAWN_EGG, BRONZE_CORYDORAS_SPAWN_EGG, BLUE_DISCUS_SPAWN_EGG,
            SIAMESE_FIGHTING_FISH_SPAWN_EGG, TIGER_BARB_SPAWN_EGG, HARLEQUIN_RASBORA_SPAWN_EGG, CLOWN_LOACH_SPAWN_EGG, DWARF_GOURAMI_SPAWN_EGG, GOLDFISH_SPAWN_EGG, ANTARCTIC_SILVERFISH_SPAWN_EGG,
            ANTARCTIC_TOOTHFISH_SPAWN_EGG, BLACKFIN_ICEFISH_SPAWN_EGG, EMERALD_ROCKCOD_SPAWN_EGG, POLAR_COD_SPAWN_EGG, GREENLAND_SHARK_SPAWN_EGG, SHORTHORN_SCULPIN_SPAWN_EGG, ATLANTIC_COD_SPAWN_EGG,
            GOLDEN_GOLDFISH_SPAWN_EGG, GOLDEN_LEOPARD_GROUPER_SPAWN_EGG, YELLOW_CHINESE_TRUMPETFISH_SPAWN_EGG, JAPANESE_HORSE_MACKEREL_SPAWN_EGG, RED_SEABREAM_SPAWN_EGG, JAPANESE_AMBERJACK_SPAWN_EGG,
            ASIAN_SHEEPSHEAD_WRASSE_SPAWN_EGG, TIGER_PUFFERFISH_SPAWN_EGG, PACIFIC_SARDINE_SPAWN_EGG, OLD_WIFE_SPAWN_EGG, EASTERN_BLUE_GROPER_SPAWN_EGG, PORT_JACKSON_SHARK_SPAWN_EGG,
            AUSTRALIAN_SALMON_SPAWN_EGG, SPOTTED_LANTERNFISH_SPAWN_EGG, SLOANES_VIPERFISH_SPAWN_EGG, HUMPBACK_ANGLERFISH_SPAWN_EGG, GULPER_EEL_SPAWN_EGG, TRIPODFISH_SPAWN_EGG,
            ABYSSAL_GRENADIER_SPAWN_EGG, SOCKEYE_SALMON_SPAWN_EGG, BULL_TROUT_SPAWN_EGG, WHITE_STURGEON_SPAWN_EGG, SIBERIAN_TAIMEN_SPAWN_EGG, ARCTIC_GRAYLING_SPAWN_EGG, SIBERIAN_STURGEON_SPAWN_EGG,
            REDSIDE_SHINER_SPAWN_EGG, ELECTRIC_YELLOW_CICHLID_SPAWN_EGG, ZEBRA_MBUNA_SPAWN_EGG, VENUSTUS_CICHLID_SPAWN_EGG, FRONTOSA_CICHLID_SPAWN_EGG, SHORE_CRAB_SPAWN_EGG, SERGEANT_MAJOR_SPAWN_EGG,
            GREAT_BARRACUDA_SPAWN_EGG, ATLANTIC_TARPON_SPAWN_EGG, QUEEN_ANGELFISH_SPAWN_EGG, BARBERFISH_SPAWN_EGG, LEOPARD_GROUPER_SPAWN_EGG, MEXICAN_HOGFISH_SPAWN_EGG, PACIFIC_HERRING_SPAWN_EGG,
            PACIFIC_HALIBUT_SPAWN_EGG, VEILED_ANGLEMOUTH_SPAWN_EGG, PERUVIAN_ANCHOVETA_SPAWN_EGG, ALASKA_POLLOCK_SPAWN_EGG, SKIPJACK_TUNA_SPAWN_EGG, FLATHEAD_GREY_MULLET_SPAWN_EGG,
            LARGEHEAD_HAIRTAIL_SPAWN_EGG, THREE_SPINED_STICKLEBACK_SPAWN_EGG, WESTERN_MOSQUITOFISH_SPAWN_EGG, GRASS_CARP_SPAWN_EGG, SILVER_CARP_SPAWN_EGG, COMMON_BLEAK_SPAWN_EGG,
            LOGGERHEAD_TURTLE_SPAWN_EGG, GREY_REEF_SHARK_SPAWN_EGG, MOON_JELLYFISH_SPAWN_EGG, MAUVE_STINGER_SPAWN_EGG, BARREL_JELLYFISH_SPAWN_EGG, FRIED_EGG_JELLYFISH_SPAWN_EGG,
            COMPASS_JELLYFISH_SPAWN_EGG, LIONS_MANE_JELLYFISH_SPAWN_EGG, AUSTRALIAN_BOX_JELLYFISH_SPAWN_EGG, PORTUGUESE_MAN_O_WAR_SPAWN_EGG, GILTHEAD_SEABREAM_SPAWN_EGG,
            EAST_ATLANTIC_PEACOCK_WRASSE_SPAWN_EGG, CARDINALFISH_SPAWN_EGG, BIG_SCALE_SAND_SMELT_SPAWN_EGG, BLACK_FACED_BLENNY_SPAWN_EGG, WIDE_EYED_FLOUNDER_SPAWN_EGG, BLIND_CAVE_TETRA_SPAWN_EGG,
            NORTHERN_CAVEFISH_SPAWN_EGG, CONGO_BLIND_BARB_SPAWN_EGG, EUROPEAN_CAVE_LOACH_SPAWN_EGG, HORNED_GOLDEN_LINE_BARBEL_SPAWN_EGG, PNAR_MAHSEER_SPAWN_EGG, COMMON_GALAXIAS_SPAWN_EGG,
            CREOLE_PERCH_SPAWN_EGG, TRAHIRA_SPAWN_EGG, GOLDEN_DORADO_SPAWN_EGG, BLOODFIN_TETRA_SPAWN_EGG, SHORT_FINNED_EEL_SPAWN_EGG, EASTERN_RAINBOWFISH_SPAWN_EGG, DESERT_PUPFISH_SPAWN_EGG,
            COLORADO_PIKEMINNOW_SPAWN_EGG, RAZORBACK_SUCKER_SPAWN_EGG, GOLIATH_TIGERFISH_SPAWN_EGG, LARGEMOUTH_YELLOWFISH_SPAWN_EGG, VUNDU_SPAWN_EGG, ROSY_BARB_SPAWN_EGG, GOONCH_SPAWN_EGG,
            CONGO_TETRA_SPAWN_EGG, UPSIDE_DOWN_CATFISH_SPAWN_EGG, CHUBBYHEAD_BARB_SPAWN_EGG, BLUE_WHALE_SPAWN_EGG, SPERM_WHALE_SPAWN_EGG, WHALE_SHARK_SPAWN_EGG, GREAT_WHITE_SHARK_SPAWN_EGG,
            TIGER_SHARK_SPAWN_EGG, GREAT_HAMMERHEAD_SPAWN_EGG, BULL_SHARK_SPAWN_EGG, BLUE_SHARK_SPAWN_EGG, ARABIAN_KILLIFISH_SPAWN_EGG, MANGAR_SPAWN_EGG, MEDAKA_SPAWN_EGG,
            BLOTCHED_SNAKEHEAD_SPAWN_EGG, SAILFIN_MOLLY_SPAWN_EGG, ALLIGATOR_GAR_SPAWN_EGG, MARBLED_LUNGFISH_SPAWN_EGG, CAPELIN_SPAWN_EGG, PACIFIC_COD_SPAWN_EGG, SKINNYCHEEK_LANTERNFISH_SPAWN_EGG,
            COMMON_JACK_MACKEREL_SPAWN_EGG, FRENCH_ANGELFISH_SPAWN_EGG, STOPLIGHT_PARROTFISH_SPAWN_EGG, ATLANTIC_BLUE_TANG_SPAWN_EGG, YELLOWTAIL_SNAPPER_SPAWN_EGG, NASSAU_GROUPER_SPAWN_EGG,
            GREEN_MORAY_SPAWN_EGG, SOUTHERN_STINGRAY_SPAWN_EGG, COMMON_STINGRAY_SPAWN_EGG, BLUESPOTTED_RIBBONTAIL_RAY_SPAWN_EGG, OCELLATE_RIVER_STINGRAY_SPAWN_EGG, BLACKTIP_REEF_SHARK_SPAWN_EGG,
            NURSE_SHARK_SPAWN_EGG, SHORTFIN_MAKO_SPAWN_EGG, CRUCIAN_CARP_SPAWN_EGG, EUROPEAN_BITTERLING_SPAWN_EGG, EUROPEAN_WEATHERFISH_SPAWN_EGG, COMMON_BARBEL_SPAWN_EGG, EURASIAN_MINNOW_SPAWN_EGG,
            BURBOT_SPAWN_EGG, WHITE_SEABREAM_SPAWN_EGG, BOGUE_SPAWN_EGG, BROWN_MEAGRE_SPAWN_EGG, COMMON_DENTEX_SPAWN_EGG, JOHN_DORY_SPAWN_EGG, GREATER_WEEVER_SPAWN_EGG, ATLANTIC_MENHADEN_SPAWN_EGG,
            STRIPED_BASS_SPAWN_EGG, BLUEFISH_SPAWN_EGG, BLACK_SEA_BASS_SPAWN_EGG, TAUTOG_SPAWN_EGG, ATLANTIC_BLUEFIN_TUNA_SPAWN_EGG, GIANT_PACIFIC_OCTOPUS_SPAWN_EGG, WOLF_EEL_SPAWN_EGG,
            LEOPARD_SHARK_SPAWN_EGG, KELP_GREENLING_SPAWN_EGG, KELP_BASS_SPAWN_EGG, BLACKSMITH_SPAWN_EGG, LONG_SNOUTED_SEAHORSE_SPAWN_EGG, COMMON_CUTTLEFISH_SPAWN_EGG, EUROPEAN_ANCHOVY_SPAWN_EGG,
            ATLANTIC_BONITO_SPAWN_EGG, TURBOT_SPAWN_EGG, ROUND_GOBY_SPAWN_EGG, SPINY_DOGFISH_SPAWN_EGG, BELUGA_STURGEON_SPAWN_EGG, EUROPEAN_EEL_SPAWN_EGG, EUROPEAN_GRAYLING_SPAWN_EGG, ASP_SPAWN_EGG,
            COMMON_NASE_SPAWN_EGG, EUROPEAN_BULLHEAD_SPAWN_EGG, HUCHEN_SPAWN_EGG, BLUEGILL_SPAWN_EGG, SMALLMOUTH_BASS_SPAWN_EGG, YELLOW_PERCH_SPAWN_EGG, WALLEYE_SPAWN_EGG, MUSKELLUNGE_SPAWN_EGG,
            BOWFIN_SPAWN_EGG, AMERICAN_PADDLEFISH_SPAWN_EGG, CUTTHROAT_TROUT_SPAWN_EGG, ELECTRIC_EEL_SPAWN_EGG, OSCAR_SPAWN_EGG, SILVER_AROWANA_SPAWN_EGG, PAYARA_SPAWN_EGG,
            MARBLED_HATCHETFISH_SPAWN_EGG, BANDED_ARCHERFISH_SPAWN_EGG, GIANT_SNAKEHEAD_SPAWN_EGG, MEKONG_GIANT_CATFISH_SPAWN_EGG, PEARL_GOURAMI_SPAWN_EGG, KRIBENSIS_SPAWN_EGG,
            LONGFIN_BANNERFISH_SPAWN_EGG, MANDARINFISH_SPAWN_EGG, YELLOW_TANG_SPAWN_EGG, CLOWN_TRIGGERFISH_SPAWN_EGG, COPPERBAND_BUTTERFLYFISH_SPAWN_EGG, FOXFACE_RABBITFISH_SPAWN_EGG,
            BLUESTREAK_CLEANER_WRASSE_SPAWN_EGG, BANGGAI_CARDINALFISH_SPAWN_EGG, BLUE_GREEN_CHROMIS_SPAWN_EGG, YELLOW_BOXFISH_SPAWN_EGG, CHINESE_TRUMPETFISH_SPAWN_EGG, GIANT_MORAY_SPAWN_EGG,
            LONGFIN_BATFISH_SPAWN_EGG, REEF_STONEFISH_SPAWN_EGG, WHITETIP_REEF_SHARK_SPAWN_EGG, GREEN_SEA_TURTLE_SPAWN_EGG, WEST_INDIAN_OCEAN_COELACANTH_SPAWN_EGG, QUEEN_TRIGGERFISH_SPAWN_EGG,
            ROYAL_GRAMMA_SPAWN_EGG, FOUREYE_BUTTERFLYFISH_SPAWN_EGG, SPOTTED_EAGLE_RAY_SPAWN_EGG, HOGFISH_SPAWN_EGG, FRENCH_GRUNT_SPAWN_EGG, GIANT_MANTA_RAY_SPAWN_EGG, EUROPEAN_CONGER_SPAWN_EGG,
            BALLAN_WRASSE_SPAWN_EGG, TUB_GURNARD_SPAWN_EGG, MONKFISH_SPAWN_EGG, THORNBACK_RAY_SPAWN_EGG, BASKING_SHARK_SPAWN_EGG, WHITING_SPAWN_EGG, EUROPEAN_HAKE_SPAWN_EGG,
            GREATER_AMBERJACK_SPAWN_EGG, BLACK_SEABREAM_SPAWN_EGG, OCEAN_SUNFISH_SPAWN_EGG, ATLANTIC_SALMON_SPAWN_EGG, CHINOOK_SALMON_SPAWN_EGG, BLACK_ROCKFISH_SPAWN_EGG,
            AUSTRALASIAN_SNAPPER_SPAWN_EGG, MACKEREL_ICEFISH_SPAWN_EGG, EDIBLE_CRAB_SPAWN_EGG, SWORDFISH_SPAWN_EGG, INDO_PACIFIC_SAILFISH_SPAWN_EGG, ATLANTIC_HALIBUT_SPAWN_EGG, ORCA_SPAWN_EGG,
            GIANT_CUTTLEFISH_SPAWN_EGG, ROOSTERFISH_SPAWN_EGG, HAWKSBILL_TURTLE_SPAWN_EGG, SHARPSNOUT_SEABREAM_SPAWN_EGG, CHUM_SALMON_SPAWN_EGG, CANARY_ROCKFISH_SPAWN_EGG, BAT_RAY_SPAWN_EGG,
            COBIA_SPAWN_EGG, DUNGENESS_CRAB_SPAWN_EGG, ARCTIC_CHAR_SPAWN_EGG, BELUGA_WHALE_SPAWN_EGG, NARWHAL_SPAWN_EGG, HUMPBACK_WHALE_SPAWN_EGG, WEEDY_SEADRAGON_SPAWN_EGG, BLACK_CRAPPIE_SPAWN_EGG,
            LAKE_STURGEON_SPAWN_EGG, CARDINAL_TETRA_SPAWN_EGG, ELECTRIC_CATFISH_SPAWN_EGG, AFRICAN_BUTTERFLYFISH_SPAWN_EGG, GIANT_FRESHWATER_STINGRAY_SPAWN_EGG, ROHU_SPAWN_EGG, JAPANESE_EEL_SPAWN_EGG,
            SPOTTED_SARATOGA_SPAWN_EGG, SOOTY_GRUNTER_SPAWN_EGG, GREATER_BLUE_RINGED_OCTOPUS_SPAWN_EGG, BOTTLENOSE_DOLPHIN_SPAWN_EGG, BALA_SHARK_SPAWN_EGG, EMPEROR_CICHLID_SPAWN_EGG,
            CUCKOO_CATFISH_SPAWN_EGG, PRINCESS_CICHLID_SPAWN_EGG, WHITE_SPOTTED_CICHLID_SPAWN_EGG, SARDINE_CICHLID_SPAWN_EGG, AUSTRALIAN_BASS_SPAWN_EGG, SILVER_PERCH_SPAWN_EGG,
            SPANGLED_PERCH_SPAWN_EGG, BOESEMANS_RAINBOWFISH_SPAWN_EGG, PURPLE_SPOTTED_GUDGEON_SPAWN_EGG, COHO_SALMON_SPAWN_EGG, PINK_SALMON_SPAWN_EGG, HUMPBACK_CHUB_SPAWN_EGG, GOLDEN_TROUT_SPAWN_EGG,
            SACRAMENTO_PERCH_SPAWN_EGG, CHINESE_SUCKER_SPAWN_EGG, PARADISE_FISH_SPAWN_EGG, WHITE_CLOUD_MOUNTAIN_MINNOW_SPAWN_EGG, YELLOWCHEEK_SPAWN_EGG, YELLOW_CATFISH_SPAWN_EGG,
            NOBLE_CRAYFISH_SPAWN_EGG, COMMON_PRAWN_SPAWN_EGG, EUROPEAN_SQUID_SPAWN_EGG, ALPINE_NEWT_SPAWN_EGG, EUROPEAN_POND_TURTLE_SPAWN_EGG, RED_STARFISH_SPAWN_EGG, SOUTHERN_BLUE_DEVIL_SPAWN_EGG,
            SENATOR_WRASSE_SPAWN_EGG, SPOTTED_WOBBEGONG_SPAWN_EGG, KING_GEORGE_WHITING_SPAWN_EGG, MADO_SPAWN_EGG, PINECONEFISH_SPAWN_EGG, BARRED_KNIFEJAW_SPAWN_EGG, PACIFIC_SAURY_SPAWN_EGG,
            OLIVE_FLOUNDER_SPAWN_EGG, THREADSAIL_FILEFISH_SPAWN_EGG, DEVILS_HOLE_PUPFISH_SPAWN_EGG, IPORANGA_BLIND_CATFISH_SPAWN_EGG, SOMALI_CAVEFISH_SPAWN_EGG, BLIND_GUDGEON_SPAWN_EGG,
            RIPON_BARBEL_SPAWN_EGG, NINGU_SPAWN_EGG, SOUTHERN_MOUTHBROODER_SPAWN_EGG, SMALLMOUTH_YELLOWFISH_SPAWN_EGG, ORANGE_RIVER_MUDFISH_SPAWN_EGG, ROCK_CATFISH_SPAWN_EGG, SNOW_TROUT_SPAWN_EGG,
            SUCKER_HEAD_SPAWN_EGG, DWARF_SNAKEHEAD_SPAWN_EGG, PEJERREY_SPAWN_EGG, STREAKED_PROCHILOD_SPAWN_EGG, SPOTTED_SORUBIM_SPAWN_EGG, CHANCHITO_SPAWN_EGG, ANTARCTIC_KRILL_SPAWN_EGG,
            BLACK_ROCKCOD_SPAWN_EGG, ANTARCTIC_SPINY_PLUNDERFISH_SPAWN_EGG, ANTARCTIC_SEA_STAR_SPAWN_EGG, IDE_SPAWN_EGG, SPINED_LOACH_SPAWN_EGG, SUNBLEAK_SPAWN_EGG, SCHNEIDER_SPAWN_EGG,
            ALLIS_SHAD_SPAWN_EGG, GREAT_CRESTED_NEWT_SPAWN_EGG, EUROPEAN_FLOUNDER_SPAWN_EGG, EUROPEAN_PILCHARD_SPAWN_EGG, COMMON_DRAGONET_SPAWN_EGG, COMMON_PANDORA_SPAWN_EGG,
            ATLANTIC_STARGAZER_SPAWN_EGG, HARBOUR_PORPOISE_SPAWN_EGG, LARGETOOTH_SAWFISH_SPAWN_EGG, SEA_LAMPREY_SPAWN_EGG, ATLANTIC_HAGFISH_SPAWN_EGG, RABBIT_FISH_SPAWN_EGG, GIANT_OARFISH_SPAWN_EGG,
            GOBLIN_SHARK_SPAWN_EGG, FRILLED_SHARK_SPAWN_EGG, COMMON_THRESHER_SPAWN_EGG, MEGAMOUTH_SHARK_SPAWN_EGG, BAIKAL_OILFISH_SPAWN_EGG, LEAFY_SEADRAGON_SPAWN_EGG, LIVE_SHARKSUCKER_SPAWN_EGG,
            OPAH_SPAWN_EGG, EUROPEAN_LOBSTER_SPAWN_EGG, EUROPEAN_SPINY_LOBSTER_SPAWN_EGG, PURPLE_SEA_URCHIN_SPAWN_EGG, RED_SEA_URCHIN_SPAWN_EGG, ANTARCTIC_SEA_URCHIN_SPAWN_EGG,
            TUBULAR_SEA_CUCUMBER_SPAWN_EGG, CROWN_OF_THORNS_STARFISH_SPAWN_EGG, ATLANTIC_HORSESHOE_CRAB_SPAWN_EGG, COMMON_HERMIT_CRAB_SPAWN_EGG, SNOW_CRAB_SPAWN_EGG, GIANT_ISOPOD_SPAWN_EGG,
            GREAT_SCALLOP_SPAWN_EGG, COMMON_CARP_SPAWN_EGG, ATLANTIC_BLUE_MARLIN_SPAWN_EGG, BLOBFISH_SPAWN_EGG, PACIFIC_BARRELEYE_SPAWN_EGG, COMMON_SOLE_SPAWN_EGG, OCEANIC_WHITETIP_SHARK_SPAWN_EGG,
            SAND_TIGER_SHARK_SPAWN_EGG, ZEBRA_SHARK_SPAWN_EGG, TROPICAL_TWO_WING_FLYINGFISH_SPAWN_EGG, PILOT_FISH_SPAWN_EGG, NORTHERN_RED_SNAPPER_SPAWN_EGG, COMMON_PLECO_SPAWN_EGG,
            WEST_INDIAN_MANATEE_SPAWN_EGG, AMAZON_RIVER_DOLPHIN_SPAWN_EGG, GANGES_RIVER_DOLPHIN_SPAWN_EGG, CHINESE_GIANT_SALAMANDER_SPAWN_EGG, HELLBENDER_SPAWN_EGG, OLM_SPAWN_EGG,
            CHINESE_SOFTSHELL_TURTLE_SPAWN_EGG, AFRICAN_SOFTSHELL_TURTLE_SPAWN_EGG, ALLIGATOR_SNAPPING_TURTLE_SPAWN_EGG, PIG_NOSED_TURTLE_SPAWN_EGG, ARRAU_TURTLE_SPAWN_EGG,
            CHAMBERED_NAUTILUS_SPAWN_EGG, GIANT_SQUID_SPAWN_EGG, HUMBOLDT_SQUID_SPAWN_EGG, COLOSSAL_SQUID_SPAWN_EGG, LEATHERBACK_TURTLE_SPAWN_EGG, VAMPIRE_SQUID_SPAWN_EGG, DUMBO_OCTOPUS_SPAWN_EGG,
            GREATER_ARGONAUT_SPAWN_EGG, MELON_COMB_JELLY_SPAWN_EGG, SEA_ANGEL_SPAWN_EGG, BLUE_SEA_DRAGON_SPAWN_EGG, PYROSOME_SPAWN_EGG, YELLOW_BELLIED_SEA_SNAKE_SPAWN_EGG,
            YELLOW_LIPPED_SEA_KRAIT_SPAWN_EGG, STRIPED_EEL_CATFISH_SPAWN_EGG, ASIAN_STINGING_CATFISH_SPAWN_EGG, ROUGH_SKINNED_NEWT_SPAWN_EGG, SILVER_CHEEKED_TOADFISH_SPAWN_EGG,
            IRUKANDJI_JELLYFISH_SPAWN_EGG, PEACOCK_MANTIS_SHRIMP_SPAWN_EGG, SKUNK_CLEANER_SHRIMP_SPAWN_EGG, BANDED_CORAL_SHRIMP_SPAWN_EGG, HARLEQUIN_SHRIMP_SPAWN_EGG, GIANT_TIGER_PRAWN_SPAWN_EGG,
            BROWN_SHRIMP_SPAWN_EGG, NORWAY_LOBSTER_SPAWN_EGG, MEDITERRANEAN_SLIPPER_LOBSTER_SPAWN_EGG, JAPANESE_SPIDER_CRAB_SPAWN_EGG, RED_KING_CRAB_SPAWN_EGG, BLUE_CRAB_SPAWN_EGG,
            GIANT_ANTARCTIC_SEA_SPIDER_SPAWN_EGG, GEOGRAPHIC_CONE_SNAIL_SPAWN_EGG, TRITONS_TRUMPET_SPAWN_EGG, QUEEN_CONCH_SPAWN_EGG, COMMON_WHELK_SPAWN_EGG, ANNULAR_SEABREAM_SPAWN_EGG,
            BLOTCHED_PICAREL_SPAWN_EGG, SAND_STEENBRAS_SPAWN_EGG, ZEBRA_SEABREAM_SPAWN_EGG, RED_PORGY_SPAWN_EGG, AXILLARY_SEABREAM_SPAWN_EGG, BLACKSPOT_SEABREAM_SPAWN_EGG, OCELLATED_WRASSE_SPAWN_EGG,
            FIVE_SPOTTED_WRASSE_SPAWN_EGG, GREY_WRASSE_SPAWN_EGG, GREEN_WRASSE_SPAWN_EGG, RED_GREEN_WRASSE_SPAWN_EGG, BROWN_WRASSE_SPAWN_EGG, PEARLY_RAZORFISH_SPAWN_EGG, TOMPOT_BLENNY_SPAWN_EGG,
            SPHINX_BLENNY_SPAWN_EGG, RED_MOUTHED_GOBY_SPAWN_EGG, GIANT_GOBY_SPAWN_EGG, INCOGNITO_GOBY_SPAWN_EGG, BROADNOSED_PIPEFISH_SPAWN_EGG, COMBER_SPAWN_EGG, BLACK_SCORPIONFISH_SPAWN_EGG,
            FORKBEARD_SPAWN_EGG, GREY_TRIGGERFISH_SPAWN_EGG, WRECKFISH_SPAWN_EGG, MARBLED_ELECTRIC_RAY_SPAWN_EGG, COMMON_EAGLE_RAY_SPAWN_EGG, FLYING_GURNARD_SPAWN_EGG, ANGELSHARK_SPAWN_EGG,
            THICKLIP_GREY_MULLET_SPAWN_EGG, GOLDEN_GREY_MULLET_SPAWN_EGG, LEERFISH_SPAWN_EGG, LITTLE_TUNNY_SPAWN_EGG, EUROPEAN_STURGEON_SPAWN_EGG, RHONE_STREBER_SPAWN_EGG,
            MEDITERRANEAN_BARBEL_SPAWN_EGG, SOUFFIA_SPAWN_EGG, FRESHWATER_BLENNY_SPAWN_EGG, EUROPEAN_BROOK_LAMPREY_SPAWN_EGG, NINESPINE_STICKLEBACK_SPAWN_EGG, EUROPEAN_SMELT_SPAWN_EGG,
            BLACK_BULLHEAD_SPAWN_EGG, ROCK_BASS_SPAWN_EGG, STERLET_SPAWN_EGG, WESTERN_TUBENOSE_GOBY_SPAWN_EGG, CORKWING_WRASSE_SPAWN_EGG, GOLDSINNY_WRASSE_SPAWN_EGG, ROCK_COOK_SPAWN_EGG,
            POUTING_SPAWN_EGG, SAITHE_SPAWN_EGG, LING_SPAWN_EGG, ROCK_GUNNEL_SPAWN_EGG, SHANNY_SPAWN_EGG, LONG_SPINED_SEA_SCORPION_SPAWN_EGG, MEDITERRANEAN_PARROTFISH_SPAWN_EGG,
            BROWN_COMBER_SPAWN_EGG, PEACOCK_BLENNY_SPAWN_EGG, RED_BLACK_TRIPLEFIN_SPAWN_EGG, BLACK_GOBY_SPAWN_EGG, LONGSPINE_SNIPEFISH_SPAWN_EGG, DERBIO_SPAWN_EGG, ATLANTIC_HORSE_MACKEREL_SPAWN_EGG,
            SHI_DRUM_SPAWN_EGG, RED_BANDFISH_SPAWN_EGG, NURSEHOUND_SPAWN_EGG, STARRY_SMOOTH_HOUND_SPAWN_EGG, TOPE_SHARK_SPAWN_EGG, BLUNTNOSE_SIXGILL_SHARK_SPAWN_EGG, PORBEAGLE_SPAWN_EGG,
            SMOOTH_HAMMERHEAD_SPAWN_EGG, UNDULATE_RAY_SPAWN_EGG, SPINY_BUTTERFLY_RAY_SPAWN_EGG, SPINY_SPIDER_CRAB_SPAWN_EGG, VELVET_CRAB_SPAWN_EGG, WARTY_CRAB_SPAWN_EGG,
            GREAT_RED_HERMIT_CRAB_SPAWN_EGG, SPINY_SQUAT_LOBSTER_SPAWN_EGG, SPOT_TAIL_MANTIS_SHRIMP_SPAWN_EGG, MUSKY_OCTOPUS_SPAWN_EGG, ATLANTIC_WHITE_SPOTTED_OCTOPUS_SPAWN_EGG,
            CONVICT_SURGEONFISH_SPAWN_EGG, MOON_WRASSE_SPAWN_EGG, HUMBUG_DAMSELFISH_SPAWN_EGG, REDBELLY_YELLOWTAIL_FUSILIER_SPAWN_EGG, BIGEYE_TREVALLY_SPAWN_EGG, TITAN_TRIGGERFISH_SPAWN_EGG,
            SCALLOPED_HAMMERHEAD_SPAWN_EGG, SILKY_SHARK_SPAWN_EGG, BLUESPOTTED_MASKRAY_SPAWN_EGG, PAINTED_SPINY_LOBSTER_SPAWN_EGG, FLOWER_CRAB_SPAWN_EGG, SPOTTED_JELLY_SPAWN_EGG,
            BLUE_STARFISH_SPAWN_EGG, LONG_SPINED_SEA_URCHIN_SPAWN_EGG, BIGFIN_REEF_SQUID_SPAWN_EGG, SPECKLED_PEACOCK_BASS_SPAWN_EGG, PIRAIBA_SPAWN_EGG, BLACK_GHOST_KNIFEFISH_SPAWN_EGG,
            WHITE_BLOTCHED_RIVER_STINGRAY_SPAWN_EGG, RUMMY_NOSE_TETRA_SPAWN_EGG, SILVER_DOLLAR_SPAWN_EGG, EUROPEAN_SPRAT_SPAWN_EGG, BLUE_WHITING_SPAWN_EGG, BAY_ANCHOVY_SPAWN_EGG,
            JAPANESE_ANCHOVY_SPAWN_EGG, CHUB_MACKEREL_SPAWN_EGG, NOMURAS_JELLYFISH_SPAWN_EGG, INDIAN_MACKEREL_SPAWN_EGG, INDIAN_OIL_SARDINE_SPAWN_EGG, SILVER_CYPRINID_SPAWN_EGG,
            STRIPED_SNAKEHEAD_SPAWN_EGG, CLIMBING_PERCH_SPAWN_EGG, WALKING_CATFISH_SPAWN_EGG, CLOWN_FEATHERBACK_SPAWN_EGG, ASIAN_AROWANA_SPAWN_EGG, RED_ASIAN_AROWANA_SPAWN_EGG, GIANT_BARB_SPAWN_EGG,
            IRIDESCENT_SHARK_SPAWN_EGG, KUHLI_LOACH_SPAWN_EGG, HILSA_SHAD_SPAWN_EGG, GIANT_RIVER_PRAWN_SPAWN_EGG, BIGHEAD_CARP_SPAWN_EGG, BLACK_CARP_SPAWN_EGG, NORTHERN_SNAKEHEAD_SPAWN_EGG,
            PALE_CHUB_SPAWN_EGG, CHINESE_MITTEN_CRAB_SPAWN_EGG, CHERRY_SHRIMP_SPAWN_EGG, RED_CHERRY_SHRIMP_SPAWN_EGG, DUBOISI_CICHLID_SPAWN_EGG, LIVINGSTONES_CICHLID_SPAWN_EGG, GOLDEN_JULIE_SPAWN_EGG,
            RED_ZEBRA_CICHLID_SPAWN_EGG, FEATHERFIN_CICHLID_SPAWN_EGG, SEMUTUNDU_SPAWN_EGG, LAKE_TANGANYIKA_SARDINE_SPAWN_EGG, LAKE_MALAWI_SARDINE_SPAWN_EGG, BANDED_TETRA_SPAWN_EGG,
            GREEN_SWORDTAIL_SPAWN_EGG, PACIFIC_FOUR_EYED_FISH_SPAWN_EGG, FIREMOUTH_CICHLID_SPAWN_EGG, CONVICT_CICHLID_SPAWN_EGG, MIDAS_CICHLID_SPAWN_EGG, GOLDEN_MIDAS_CICHLID_SPAWN_EGG,
            JAGUAR_CICHLID_SPAWN_EGG, TROPICAL_GAR_SPAWN_EGG, MACHACA_SPAWN_EGG, CENTRAL_AMERICAN_RIVER_TURTLE_SPAWN_EGG, MEXICAN_BLIND_BROTULA_SPAWN_EGG, CUBAN_CICHLID_SPAWN_EGG,
            SIRAJO_GOBY_SPAWN_EGG, SOUTHERN_PLATYFISH_SPAWN_EGG, WOLF_CICHLID_SPAWN_EGG, CUBAN_GAR_SPAWN_EGG, FILESPINE_CHULIN_SPAWN_EGG, CORVINA_DRUM_SPAWN_EGG, ARGENTINE_HAKE_SPAWN_EGG,
            FUEGIAN_SPRAT_SPAWN_EGG, PLOWNOSE_CHIMAERA_SPAWN_EGG, CHILEAN_CLINGFISH_SPAWN_EGG, COMMERSONS_DOLPHIN_SPAWN_EGG, SOUTHERN_KING_CRAB_SPAWN_EGG, JUAN_FERNANDEZ_LOBSTER_SPAWN_EGG,
            RED_CUSK_EEL_SPAWN_EGG, CHILEAN_ABALONE_SPAWN_EGG, PATAGONIAN_BLENNIE_SPAWN_EGG, REDSPOTTED_CATSHARK_SPAWN_EGG, HELIANTHUS_SUN_STAR_SPAWN_EGG, GLASS_CATFISH_SPAWN_EGG,
            RED_TAILED_BLACK_SHARK_SPAWN_EGG, FIRE_EEL_SPAWN_EGG, RETICULATED_HILLSTREAM_LOACH_SPAWN_EGG, WATERFALL_CLIMBING_CAVE_FISH_SPAWN_EGG, LAKE_TAAL_SNAKE_SPAWN_EGG, SAWBWA_BARB_SPAWN_EGG,
            FRESHWATER_SARDINELLA_SPAWN_EGG, SIAMESE_TIGERFISH_SPAWN_EGG, KISSING_GOURAMI_SPAWN_EGG, TINFOIL_BARB_SPAWN_EGG, MALDIVE_ANEMONEFISH_SPAWN_EGG, YELLOWBACK_FUSILIER_SPAWN_EGG,
            QUEEN_CORIS_SPAWN_EGG, INDIAN_OCEAN_HUMPBACK_DOLPHIN_SPAWN_EGG, PUFFADDER_SHYSHARK_SPAWN_EGG, ROMAN_SEABREAM_SPAWN_EGG, RED_STEENBRAS_SPAWN_EGG, GEM_TANG_SPAWN_EGG,
            SHORT_TAIL_NURSE_SHARK_SPAWN_EGG, KNYSNA_SEAHORSE_SPAWN_EGG, PYJAMA_SHARK_SPAWN_EGG);
    }
}
