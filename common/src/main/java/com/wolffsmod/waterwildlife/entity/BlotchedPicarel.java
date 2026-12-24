package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blotched picarel, Laxierfisch, mendole. A dark blotch on each flank; males turn brilliant with blue lines. */
public class BlotchedPicarel extends WildFish
{
    public BlotchedPicarel(EntityType<? extends BlotchedPicarel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLOTCHED_PICAREL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blotched_picarel.";
    }
}
