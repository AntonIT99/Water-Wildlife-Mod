package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Basking shark, Riesenhai, requin pèlerin. Swims with its mouth agape and strains plankton. */
public class BaskingShark extends WildFish
{
    public BaskingShark(EntityType<? extends BaskingShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BASKING_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.basking_shark.";
    }
}
