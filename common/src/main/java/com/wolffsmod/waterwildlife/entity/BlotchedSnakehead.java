package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blotched snakehead, Gefleckter Schlangenkopf, tête-de-serpent tachetée. Breathes air and lies in wait among the weeds. */
public class BlotchedSnakehead extends WildFish
{
    public BlotchedSnakehead(EntityType<? extends BlotchedSnakehead> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLOTCHED_SNAKEHEAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blotched_snakehead.";
    }
}
