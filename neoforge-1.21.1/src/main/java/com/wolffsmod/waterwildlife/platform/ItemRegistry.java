package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.neoforge.common.DeferredSpawnEggItem;
import net.neoforged.neoforge.registries.DeferredRegister;

import net.minecraft.ChatFormatting;
import net.minecraft.core.registries.Registries;
import net.minecraft.network.chat.Component;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.TooltipFlag;

import java.util.List;
import java.util.function.Supplier;

public final class ItemRegistry
{
    private static final DeferredRegister<Item> ITEMS = DeferredRegister.create(Registries.ITEM, WaterWildlife.MOD_ID);

    private ItemRegistry()
    {}

    public static Supplier<Item> spawnEgg(String name, Supplier<? extends EntityType<? extends Mob>> type, String scientificName, int background, int spots)
    {
        return ITEMS.register(name, () -> new WildlifeSpawnEgg(type, scientificName, background, spots));
    }

    static void attach(IEventBus modBus)
    {
        ITEMS.register(modBus);
    }

    /** Shows the scientific name, which also makes the creative search find the egg by it. */
    private static final class WildlifeSpawnEgg extends DeferredSpawnEggItem
    {
        private final Component scientificName;

        private WildlifeSpawnEgg(Supplier<? extends EntityType<? extends Mob>> type, String scientificName, int background, int spots)
        {
            super(type, background, spots, new Properties());
            this.scientificName = Component.literal(scientificName).withStyle(ChatFormatting.GRAY, ChatFormatting.ITALIC);
        }

        @Override
        public void appendHoverText(ItemStack stack, TooltipContext context, List<Component> lines, TooltipFlag flag)
        {
            lines.add(this.scientificName);
            super.appendHoverText(stack, context, lines, flag);
        }
    }
}
