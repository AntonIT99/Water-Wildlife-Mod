package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.client.aquarium.AquariumMesh;
import com.wolffsmod.waterwildlife.registry.WildlifeBlocks;
import net.neoforged.neoforge.client.ChunkRenderTypeSet;
import net.neoforged.neoforge.client.event.ModelEvent;
import net.neoforged.neoforge.client.model.BakedModelWrapper;
import net.neoforged.neoforge.client.model.data.ModelData;
import net.neoforged.neoforge.client.model.data.ModelProperty;
import org.jetbrains.annotations.Nullable;

import net.minecraft.client.renderer.RenderType;
import net.minecraft.client.renderer.block.BlockModelShaper;
import net.minecraft.client.renderer.block.model.BakedQuad;
import net.minecraft.client.resources.model.BakedModel;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.BlockAndTintGetter;
import net.minecraft.world.level.block.state.BlockState;

import java.util.List;

/** The model of an aquarium, which depends on its neighbours and on what is in it. */
final class AquariumModel extends BakedModelWrapper<BakedModel>
{
    private static final ModelProperty<AquariumMesh> MESH = new ModelProperty<>();
    private static final ChunkRenderTypeSet LAYERS = ChunkRenderTypeSet.of(RenderType.cutout(), RenderType.translucent());

    private AquariumModel(BakedModel plain)
    {
        super(plain);
    }

    static void onModifyBakingResult(ModelEvent.ModifyBakingResult event)
    {
        WildlifeBlocks.aquariums().forEach(block -> block.getStateDefinition().getPossibleStates()
            .forEach(state -> event.getModels().computeIfPresent(BlockModelShaper.stateToModelLocation(state), (id, plain) -> new AquariumModel(plain))));
    }

    @Override
    public ModelData getModelData(BlockAndTintGetter level, BlockPos pos, BlockState state, ModelData data)
    {
        return data.derive().with(MESH, AquariumMesh.of(level, pos, state)).build();
    }

    @Override
    public ChunkRenderTypeSet getRenderTypes(BlockState state, RandomSource random, ModelData data)
    {
        return LAYERS;
    }

    @Override
    public List<BakedQuad> getQuads(@Nullable BlockState state, @Nullable Direction side, RandomSource random, ModelData data, @Nullable RenderType layer)
    {
        AquariumMesh mesh = data.get(MESH);
        return mesh == null || side != null ? List.of() : mesh.quads(layer == RenderType.translucent());
    }
}
