package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Frilled shark, Kragenhai, requin-lézard. An eel-like shark with a collar of gills and 300 teeth. */
public class FrilledShark extends WildFish
{
    public FrilledShark(EntityType<? extends FrilledShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FRILLED_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.frilled_shark.";
    }
}
