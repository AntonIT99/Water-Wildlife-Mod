package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Grey reef shark, Grauer Riffhai, requin gris de récif. Arches its back as a warning before it defends itself. */
public class GreyReefShark extends WildFish
{
    public GreyReefShark(EntityType<? extends GreyReefShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREY_REEF_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.grey_reef_shark.";
    }
}
