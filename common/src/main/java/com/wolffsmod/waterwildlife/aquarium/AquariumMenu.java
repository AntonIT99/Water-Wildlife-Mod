package com.wolffsmod.waterwildlife.aquarium;

import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.guide.TankReport;
import com.wolffsmod.waterwildlife.platform.Network;
import com.wolffsmod.waterwildlife.registry.WildlifeBlocks;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import com.wolffsmod.waterwildlife.world.Tank;
import com.wolffsmod.waterwildlife.world.Tanks;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.sounds.SoundSource;
import net.minecraft.world.Container;
import net.minecraft.world.SimpleContainer;
import net.minecraft.world.SimpleMenuProvider;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.player.Inventory;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.inventory.AbstractContainerMenu;
import net.minecraft.world.inventory.DataSlot;
import net.minecraft.world.inventory.Slot;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.SpawnEggItem;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.state.BlockState;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** The window of an aquarium: who lives in it and what they need, a slot for their food, and the light. */
public class AquariumMenu extends AbstractContainerMenu
{
    public static final int FOOD_X = 8;
    public static final int FOOD_Y = 114;
    public static final int INVENTORY_X = 30;
    public static final int INVENTORY_Y = 146;
    public static final int LIGHT_BUTTON = 0;

    private static final int COLUMNS = 9;
    private static final int ROWS = 3;
    private static final int SLOT = 18;
    private static final int HOTBAR_GAP = 4;
    private static final int NEWS_INTERVAL = 20;

    private final Container food;
    private final DataSlot lit = DataSlot.standalone();
    @Nullable
    private final ServerPlayer viewer;
    private final BlockPos pos;
    private int untilNews;

    /** The client's side of it, which learns everything from the server. */
    public AquariumMenu(int id, Inventory inventory)
    {
        this(id, inventory, new SimpleContainer(1), null, BlockPos.ZERO);
    }

    private AquariumMenu(int id, Inventory inventory, Container food, @Nullable ServerPlayer viewer, BlockPos pos)
    {
        super(WildlifeBlocks.AQUARIUM_MENU.get(), id);
        this.food = food;
        this.viewer = viewer;
        this.pos = pos;
        addSlot(new Slot(food, 0, FOOD_X, FOOD_Y)
        {
            @Override
            public boolean mayPlace(ItemStack stack)
            {
                return AquariumEntity.isFood(stack);
            }
        });
        for (int row = 0; row < ROWS; row++)
            for (int column = 0; column < COLUMNS; column++)
                addSlot(new Slot(inventory, COLUMNS + row * COLUMNS + column, INVENTORY_X + column * SLOT, INVENTORY_Y + row * SLOT));
        for (int column = 0; column < COLUMNS; column++)
            addSlot(new Slot(inventory, column, INVENTORY_X + column * SLOT, INVENTORY_Y + ROWS * SLOT + HOTBAR_GAP));
        addDataSlot(this.lit);
    }

    static void open(ServerPlayer viewer, BlockPos pos)
    {
        AquariumEntity feeder = feeder(viewer.level(), pos);
        if (feeder != null)
            viewer.openMenu(new SimpleMenuProvider((id, inventory, player) -> new AquariumMenu(id, inventory, feeder, viewer, pos), Component.translatable("container.waterwildlife.aquarium")));
    }

    /** The block of an aquarium whose food the window shows: one that has some, or else always the same. */
    @Nullable
    static AquariumEntity feeder(Level level, BlockPos pos)
    {
        AquariumEntity first = null;
        for (BlockPos at : Aquariums.blocks(level, pos))
        {
            if (!(level.getBlockEntity(at) instanceof AquariumEntity entity))
                continue;
            if (!entity.isEmpty())
                return entity;
            if (first == null || at.compareTo(first.getBlockPos()) < 0)
                first = entity;
        }
        return first;
    }

    public boolean isLit()
    {
        return this.lit.get() != 0;
    }

    @Override
    public boolean stillValid(Player player)
    {
        return this.food.stillValid(player) || player.level().getBlockState(this.pos).getBlock() instanceof AquariumBlock && player.distanceToSqr(this.pos.getCenter()) < 64.0;
    }

    @Override
    public boolean clickMenuButton(Player player, int button)
    {
        BlockState state = player.level().getBlockState(this.pos);
        if (button != LIGHT_BUTTON || this.viewer == null || !(state.getBlock() instanceof AquariumBlock))
            return false;
        Aquariums.set(player.level(), this.pos, AquariumBlock.LIT, !state.getValue(AquariumBlock.LIT));
        player.level().playSound(null, this.pos, SoundEvents.LEVER_CLICK, SoundSource.BLOCKS, 0.3F, 0.6F);
        return true;
    }

    @Override
    public void broadcastChanges()
    {
        if (this.viewer != null)
        {
            BlockState state = this.viewer.level().getBlockState(this.pos);
            this.lit.set(state.getBlock() instanceof AquariumBlock && state.getValue(AquariumBlock.LIT) ? 1 : 0);
            if (this.untilNews-- <= 0)
            {
                this.untilNews = NEWS_INTERVAL;
                Network.showAquarium(this.viewer, news(this.viewer.serverLevel(), this.pos));
            }
        }
        super.broadcastChanges();
    }

    @Override
    public ItemStack quickMoveStack(Player player, int index)
    {
        Slot slot = this.slots.get(index);
        if (!slot.hasItem())
            return ItemStack.EMPTY;
        ItemStack stack = slot.getItem();
        ItemStack before = stack.copy();
        int inventoryEnd = this.slots.size();
        if (index == 0 ? !moveItemStackTo(stack, 1, inventoryEnd, true) : !moveItemStackTo(stack, 0, 1, false))
            return ItemStack.EMPTY;
        if (stack.isEmpty())
            slot.setByPlayer(ItemStack.EMPTY);
        else
            slot.setChanged();
        return before;
    }

    // ---- news

    /** Who lives in it, the most numerous first, and how one of each kind fares. */
    static AquariumNews news(ServerLevel level, BlockPos pos)
    {
        Map<EntityType<?>, List<Mob>> kinds = new LinkedHashMap<>();
        for (Mob mob : Aquariums.animals(level, Aquariums.blocks(level, pos)))
            kinds.computeIfAbsent(mob.getType(), type -> new ArrayList<>()).add(mob);
        List<AquariumNews.Resident> residents = kinds.values().stream()
            .sorted(Comparator.comparingInt((List<Mob> kind) -> -kind.size()).thenComparing(kind -> kind.get(0).getType().getDescriptionId())).map(AquariumMenu::resident).toList();
        Tank tank = Tanks.of(level).at(level, pos);
        return new AquariumNews(tank == null ? Component.translatable("container.waterwildlife.aquarium.dry") : TankReport.water(level, tank), residents);
    }

    private static AquariumNews.Resident resident(List<Mob> kind)
    {
        // The largest one is the most likely to be able to breed, and who could but does not is what one wants to know about.
        Mob example = kind.stream().max(Comparator.comparingDouble(mob -> mob instanceof WildAnimal fish ? fish.length() : 0.0)).orElseThrow();
        if (example instanceof WildAnimal fish)
            return new AquariumNews.Resident(id(WildlifeItems.fish(fish.species())), kind.size(), TankReport.of(fish));
        Item egg = SpawnEggItem.byId(example.getType());
        return new AquariumNews.Resident(id(egg == null ? Items.WATER_BUCKET : egg), kind.size(), List.of(example.getType().getDescription()));
    }

    private static String id(Item item)
    {
        return BuiltInRegistries.ITEM.getKey(item).toString();
    }
}
