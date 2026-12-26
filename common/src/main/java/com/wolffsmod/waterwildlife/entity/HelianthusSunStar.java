package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** South American Sun Star, Südamerikanischer Sonnenstern, Soleil de mer du Chili. */
public class HelianthusSunStar extends WildWalker
{
    public HelianthusSunStar(EntityType<? extends HelianthusSunStar> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HELIANTHUS_SUN_STAR;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.helianthus_sun_star.";
    }
}
