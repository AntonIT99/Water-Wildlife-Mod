package com.wolffsmod.waterwildlife.platform;

import com.mojang.datafixers.Products;
import com.mojang.serialization.MapCodec;
import com.mojang.serialization.codecs.RecordCodecBuilder;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.fishing.Catches;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.neoforge.common.loot.IGlobalLootModifier;
import net.neoforged.neoforge.common.loot.LootModifier;
import net.neoforged.neoforge.registries.DeferredRegister;
import net.neoforged.neoforge.registries.NeoForgeRegistries;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.storage.loot.BuiltInLootTables;
import net.minecraft.world.level.storage.loot.LootContext;
import net.minecraft.world.level.storage.loot.LootTable;
import net.minecraft.world.level.storage.loot.predicates.LootItemCondition;

import java.util.function.Supplier;

import it.unimi.dsi.fastutil.objects.ObjectArrayList;

/** Hands what a rod catches to {@link Catches}, and looks up vanilla's tables for it. */
public final class FishingLoot
{
    private static final DeferredRegister<MapCodec<? extends IGlobalLootModifier>> MODIFIERS = DeferredRegister.create(NeoForgeRegistries.Keys.GLOBAL_LOOT_MODIFIER_SERIALIZERS, WaterWildlife.MOD_ID);
    private static final Supplier<MapCodec<FishingModifier>> FISHING = MODIFIERS.register("fishing",
        () -> RecordCodecBuilder.mapCodec(instance -> FishingModifier.start(instance).apply(instance, FishingModifier::new)));

    private FishingLoot()
    {}

    public static LootTable junk(ServerLevel level)
    {
        return level.getServer().reloadableRegistries().getLootTable(BuiltInLootTables.FISHING_JUNK);
    }

    public static LootTable treasure(ServerLevel level)
    {
        return level.getServer().reloadableRegistries().getLootTable(BuiltInLootTables.FISHING_TREASURE);
    }

    static void attach(IEventBus modBus)
    {
        MODIFIERS.register(modBus);
    }

    private static final class FishingModifier extends LootModifier
    {
        private FishingModifier(LootItemCondition[] conditions)
        {
            super(conditions);
        }

        private static Products.P1<RecordCodecBuilder.Mu<FishingModifier>, LootItemCondition[]> start(RecordCodecBuilder.Instance<FishingModifier> instance)
        {
            return codecStart(instance);
        }

        @Override
        protected ObjectArrayList<ItemStack> doApply(ObjectArrayList<ItemStack> loot, LootContext context)
        {
            return new ObjectArrayList<>(Catches.replace(loot, context));
        }

        @Override
        public MapCodec<? extends IGlobalLootModifier> codec()
        {
            return FISHING.get();
        }
    }
}
