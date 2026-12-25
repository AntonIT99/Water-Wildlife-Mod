package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bluntnose sixgill shark, Stumpfnasen-Sechskiemerhai, requin griset. A giant of the deep with six gill slits and green eyes. */
public class BluntnoseSixgillShark extends WildFish
{
    public BluntnoseSixgillShark(EntityType<? extends BluntnoseSixgillShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUNTNOSE_SIXGILL_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bluntnose_sixgill_shark.";
    }
}
