package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pink salmon, Buckellachs, saumon rose. Spawning males grow a high hump. */
public class PinkSalmon extends WildFish
{
    public PinkSalmon(EntityType<? extends PinkSalmon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PINK_SALMON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pink_salmon.";
    }
}
