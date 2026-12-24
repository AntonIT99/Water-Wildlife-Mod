package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Megamouth shark, Riesenmaulhai, requin grande gueule. Unknown until 1976, it strains krill out of the deep. */
public class MegamouthShark extends WildFish
{
    public MegamouthShark(EntityType<? extends MegamouthShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MEGAMOUTH_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.megamouth_shark.";
    }
}
