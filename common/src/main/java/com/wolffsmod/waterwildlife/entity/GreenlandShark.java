package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Greenland shark, Grönlandhai, requin du Groenland. Slow, huge, and older than any other animal with a backbone. */
public class GreenlandShark extends WildFish
{
    public GreenlandShark(EntityType<? extends GreenlandShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREENLAND_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.greenland_shark.";
    }
}
