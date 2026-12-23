package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Fried egg jellyfish, Spiegeleiqualle, méduse œuf au plat. Carries algae in its arms, and little fish hide there. */
public class FriedEggJellyfish extends WildJellyfish
{
    public FriedEggJellyfish(EntityType<? extends FriedEggJellyfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FRIED_EGG_JELLYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.fried_egg_jellyfish.";
    }
}
