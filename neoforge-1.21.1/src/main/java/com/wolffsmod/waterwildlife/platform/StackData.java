package com.wolffsmod.waterwildlife.platform;

import com.mojang.serialization.Codec;
import com.wolffsmod.waterwildlife.WaterWildlife;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.neoforge.registries.DeferredRegister;

import net.minecraft.core.component.DataComponentType;
import net.minecraft.core.component.DataComponents;
import net.minecraft.core.registries.Registries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.codec.ByteBufCodecs;
import net.minecraft.util.ExtraCodecs;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.component.CustomData;

import java.util.function.Consumer;
import java.util.function.Supplier;

/** What an item remembers beyond its kind. The later version keeps it in components, the earlier one in NBT. */
public final class StackData
{
    private static final DeferredRegister<DataComponentType<?>> COMPONENTS = DeferredRegister.create(Registries.DATA_COMPONENT_TYPE, WaterWildlife.MOD_ID);
    private static final Supplier<DataComponentType<Integer>> LENGTH = COMPONENTS.register("length",
        () -> DataComponentType.<Integer>builder().persistent(ExtraCodecs.POSITIVE_INT).networkSynchronized(ByteBufCodecs.VAR_INT).build());

    private static final Supplier<DataComponentType<String>> VARIANT = COMPONENTS.register("variant",
        () -> DataComponentType.<String>builder().persistent(Codec.STRING).networkSynchronized(ByteBufCodecs.STRING_UTF8).build());
    private static final Supplier<DataComponentType<Integer>> AIR = COMPONENTS.register("air",
        () -> DataComponentType.<Integer>builder().persistent(ExtraCodecs.NON_NEGATIVE_INT).networkSynchronized(ByteBufCodecs.VAR_INT).build());

    private StackData()
    {}

    /** Length of a fish in cm, or 0 if it has none. */
    public static int length(ItemStack stack)
    {
        return stack.getOrDefault(LENGTH.get(), 0);
    }

    public static void setLength(ItemStack stack, int length)
    {
        stack.set(LENGTH.get(), length);
    }

    /** What the item of a block knows about what is in it. Changing the result changes nothing. */
    public static CompoundTag blockData(ItemStack stack)
    {
        return stack.getOrDefault(DataComponents.BLOCK_ENTITY_DATA, CustomData.EMPTY).copyTag();
    }

    /** The name of its colour, or an empty one if it has the usual one. */
    public static String variant(ItemStack stack)
    {
        return stack.getOrDefault(VARIANT.get(), "");
    }

    public static void setVariant(ItemStack stack, String variant)
    {
        stack.set(VARIANT.get(), variant);
    }

    /** What is left in a diving tank, or 0 if it was never filled. */
    public static int air(ItemStack stack)
    {
        return stack.getOrDefault(AIR.get(), 0);
    }

    public static void setAir(ItemStack stack, int air)
    {
        stack.set(AIR.get(), air);
    }

    /** What a bucket knows about the animal in it. Changing the result changes nothing. */
    public static CompoundTag bucketData(ItemStack stack)
    {
        return stack.getOrDefault(DataComponents.BUCKET_ENTITY_DATA, CustomData.EMPTY).copyTag();
    }

    public static void updateBucketData(ItemStack stack, Consumer<CompoundTag> change)
    {
        CustomData.update(DataComponents.BUCKET_ENTITY_DATA, stack, change);
    }

    static void attach(IEventBus modBus)
    {
        COMPONENTS.register(modBus);
    }
}
