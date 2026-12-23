package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.item.Fillets;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.neoforge.registries.DeferredRegister;

import net.minecraft.core.HolderLookup;
import net.minecraft.core.NonNullList;
import net.minecraft.core.registries.Registries;
import net.minecraft.tags.TagKey;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.crafting.CraftingBookCategory;
import net.minecraft.world.item.crafting.CraftingInput;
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
    private static final Supplier<RecipeSerializer<?>> FILLET = SERIALIZERS.register("fillet",
        () -> new SimpleCraftingRecipeSerializer<>(category -> new CuttingRecipe(category, Recipes.FILLET, "fish", WildlifeItems.RAW_FISH_FILLET)));
    private static final Supplier<RecipeSerializer<?>> OCTOPUS_ARM = SERIALIZERS.register("octopus_arm",
        () -> new SimpleCraftingRecipeSerializer<>(category -> new CuttingRecipe(category, Recipes.OCTOPUS_ARM, "octopuses", WildlifeItems.RAW_OCTOPUS_ARM)));

    private Recipes()
    {}

    static void attach(IEventBus modBus)
    {
        SERIALIZERS.register(modBus);
    }

    /** One animal becomes as many pieces of its meat as it is large. */
    private static final class CuttingRecipe extends CustomRecipe
    {
        private final Supplier<RecipeSerializer<?>> serializer;
        private final TagKey<Item> animals;
        private final Supplier<Item> meat;

        private CuttingRecipe(CraftingBookCategory category, Supplier<RecipeSerializer<?>> serializer, String animals, Supplier<Item> meat)
        {
            super(category);
            this.serializer = serializer;
            this.animals = TagKey.create(Registries.ITEM, WaterWildlife.id(animals));
            this.meat = meat;
        }

        @Override
        public boolean matches(CraftingInput grid, Level level)
        {
            return Fillets.cut(grid.items()).is(this.meat.get());
        }

        @Override
        public ItemStack assemble(CraftingInput grid, HolderLookup.Provider registries)
        {
            return Fillets.cut(grid.items());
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
            return NonNullList.of(Ingredient.EMPTY, Ingredient.of(this.animals));
        }

        @Override
        public ItemStack getResultItem(HolderLookup.Provider registries)
        {
            return new ItemStack(this.meat.get());
        }

        @Override
        public RecipeSerializer<?> getSerializer()
        {
            return this.serializer.get();
        }
    }
}
