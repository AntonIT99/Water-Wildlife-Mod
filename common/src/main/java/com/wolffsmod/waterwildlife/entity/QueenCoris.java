package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Queen Coris, Königin-Junker, Girelle reine. */
public class QueenCoris extends WildFish
{
    public QueenCoris(EntityType<? extends QueenCoris> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.QUEEN_CORIS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.queen_coris.";
    }
}
