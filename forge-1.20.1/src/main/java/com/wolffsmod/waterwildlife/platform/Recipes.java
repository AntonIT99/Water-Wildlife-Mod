package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.item.Fillets;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import net.minecraftforge.eventbus.api.IEventBus;
import net.minecraftforge.registries.DeferredRegister;

import net.minecraft.core.NonNullList;
import net.minecraft.core.RegistryAccess;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.tags.TagKey;
import net.minecraft.world.inventory.CraftingContainer;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.crafting.CraftingBookCategory;
import net.minecraft.world.item.crafting.CustomRecipe;
import net.minecraft.world.item.crafting.Ingredient;
import net.minecraft.world.item.crafting.RecipeSerializer;
import net.minecraft.world.item.crafting.SimpleCraftingRecipeSerializer;
import net.minecraft.world.level.Level;

import java.util.function.Supplier;

/** The recipes that no data file can describe. */
final class Recipes
{
    private static final DeferredRegister<RecipeSerializer<?>> SERIALIZERS = DeferredRegister.create(Registries.RECIPE_SERIALIZER, WaterWildlife.MOD_ID);
    private static final Supplier<RecipeSerializer<?>> FILLET = SERIALIZERS.register("fillet", () -> new SimpleCraftingRecipeSerializer<>(FilletRecipe::new));
    private static final TagKey<Item> FISH = TagKey.create(Registries.ITEM, WaterWildlife.id("fish"));

    private Recipes()
    {}

    static void attach(IEventBus modBus)
    {
        SERIALIZERS.register(modBus);
    }

    /** One fish becomes as many fillets as it is large. */
    private static final class FilletRecipe extends CustomRecipe
    {
        private FilletRecipe(ResourceLocation id, CraftingBookCategory category)
        {
            super(id, category);
        }

        @Override
        public boolean matches(CraftingContainer grid, Level level)
        {
            return !Fillets.cut(grid.getItems()).isEmpty();
        }

        @Override
        public ItemStack assemble(CraftingContainer grid, RegistryAccess registries)
        {
            return Fillets.cut(grid.getItems());
        }

        @Override
        public boolean canCraftInDimensions(int width, int height)
        {
            return true;
        }

        // Unlike other special recipes, this one is simple enough for the recipe book to show it.

        @Override
        public boolean isSpecial()
        {
            return false;
        }

        @Override
        public NonNullList<Ingredient> getIngredients()
        {
            return NonNullList.of(Ingredient.EMPTY, Ingredient.of(FISH));
        }

        @Override
        public ItemStack getResultItem(RegistryAccess registries)
        {
            return new ItemStack(WildlifeItems.RAW_FISH_FILLET.get());
        }

        @Override
        public RecipeSerializer<?> getSerializer()
        {
            return FILLET.get();
        }
    }
}
