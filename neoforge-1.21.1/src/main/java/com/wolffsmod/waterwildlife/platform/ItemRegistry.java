package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.neoforge.common.DeferredSpawnEggItem;
import net.neoforged.neoforge.registries.DeferredRegister;

import net.minecraft.ChatFormatting;
import net.minecraft.core.component.DataComponents;
import net.minecraft.core.registries.Registries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.chat.Component;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.MobBucketItem;
import net.minecraft.world.item.TooltipFlag;
import net.minecraft.world.item.component.CustomData;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.material.Fluids;

import java.util.List;
import java.util.function.BiConsumer;
import java.util.function.Supplier;

public final class ItemRegistry
{
    private static final DeferredRegister<Item> ITEMS = DeferredRegister.create(Registries.ITEM, WaterWildlife.MOD_ID);

    private ItemRegistry()
    {}

    public static Supplier<Item> spawnEgg(String name, Supplier<? extends EntityType<? extends Mob>> type, String scientificName, int background, int spots)
    {
        return spawnEgg(name, type, scientificName, background, spots, new CompoundTag());
    }

    /** One whose animals all have these traits, given in the words of their saved data. */
    public static Supplier<Item> spawnEgg(String name, Supplier<? extends EntityType<? extends Mob>> type, String scientificName, int background, int spots, CompoundTag traits)
    {
        return ITEMS.register(name, () -> new WildlifeSpawnEgg(type, scientificName, background, spots, traits));
    }

    public static Supplier<Item> item(String name, Supplier<Item.Properties> properties)
    {
        return ITEMS.register(name, () -> new Item(properties.get()));
    }

    /** An item with a class of its own. */
    public static Supplier<Item> custom(String name, Supplier<Item> item)
    {
        return ITEMS.register(name, item);
    }

    /** An item with lines of its own below its name. */
    public static Supplier<Item> item(String name, Supplier<Item.Properties> properties, BiConsumer<ItemStack, List<Component>> tooltip)
    {
        return ITEMS.register(name, () -> new DescribedItem(properties.get(), tooltip));
    }

    /** The item that places a block, with lines of its own below its name. */
    public static Supplier<Item> block(String name, Supplier<? extends Block> block, BiConsumer<ItemStack, List<Component>> tooltip)
    {
        return ITEMS.register(name, () -> new DescribedBlock(block.get(), tooltip));
    }

    public static Supplier<Item> fishBucket(String name, Supplier<? extends EntityType<? extends Mob>> type, BiConsumer<ItemStack, List<Component>> tooltip)
    {
        return ITEMS.register(name, () -> new FishBucket(type, tooltip));
    }

    static void attach(IEventBus modBus)
    {
        ITEMS.register(modBus);
    }

    private static final class DescribedItem extends Item
    {
        private final BiConsumer<ItemStack, List<Component>> tooltip;

        private DescribedItem(Properties properties, BiConsumer<ItemStack, List<Component>> tooltip)
        {
            super(properties);
            this.tooltip = tooltip;
        }

        @Override
        public void appendHoverText(ItemStack stack, TooltipContext context, List<Component> lines, TooltipFlag flag)
        {
            this.tooltip.accept(stack, lines);
            super.appendHoverText(stack, context, lines, flag);
        }
    }

    private static final class DescribedBlock extends BlockItem
    {
        private final BiConsumer<ItemStack, List<Component>> tooltip;

        private DescribedBlock(Block block, BiConsumer<ItemStack, List<Component>> tooltip)
        {
            super(block, new Properties());
            this.tooltip = tooltip;
        }

        @Override
        public void appendHoverText(ItemStack stack, TooltipContext context, List<Component> lines, TooltipFlag flag)
        {
            this.tooltip.accept(stack, lines);
            super.appendHoverText(stack, context, lines, flag);
        }
    }

    private static final class FishBucket extends MobBucketItem
    {
        private final BiConsumer<ItemStack, List<Component>> tooltip;

        private FishBucket(Supplier<? extends EntityType<? extends Mob>> type, BiConsumer<ItemStack, List<Component>> tooltip)
        {
            super(type.get(), Fluids.WATER, SoundEvents.BUCKET_EMPTY_FISH, new Properties().stacksTo(1).component(DataComponents.BUCKET_ENTITY_DATA, CustomData.EMPTY));
            this.tooltip = tooltip;
        }

        @Override
        public void appendHoverText(ItemStack stack, TooltipContext context, List<Component> lines, TooltipFlag flag)
        {
            this.tooltip.accept(stack, lines);
            super.appendHoverText(stack, context, lines, flag);
        }
    }

    /** Shows the scientific name, which also makes the creative search find the egg by it. */
    private static final class WildlifeSpawnEgg extends DeferredSpawnEggItem
    {
        private final Component scientificName;

        private WildlifeSpawnEgg(Supplier<? extends EntityType<? extends Mob>> type, String scientificName, int background, int spots, CompoundTag traits)
        {
            super(type, background, spots, traits.isEmpty() ? new Properties() : new Properties().component(DataComponents.ENTITY_DATA, CustomData.of(complete(type.get(), traits))));
            this.scientificName = Component.literal(scientificName).withStyle(ChatFormatting.GRAY, ChatFormatting.ITALIC);
        }

        /** The game saves no entity data without the kind of entity. */
        private static CompoundTag complete(EntityType<?> type, CompoundTag traits)
        {
            CompoundTag data = traits.copy();
            data.putString("id", EntityType.getKey(type).toString());
            return data;
        }

        @Override
        public void appendHoverText(ItemStack stack, TooltipContext context, List<Component> lines, TooltipFlag flag)
        {
            lines.add(this.scientificName);
            super.appendHoverText(stack, context, lines, flag);
        }
    }
}
